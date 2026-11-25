"""One live WebSocket connection: final utterances (text) -> transcript turns -> Gemini help.

STT runs in the browser, so this layer only sees text. Any future STT provider (browser- or
server-side) just has to produce `utterance` events with the same shape.

Wire protocol (JSON text frames):
  client -> server:
    hello{session_id?}            start a new session, or resume after a reconnect
    utterance{text, t_start, t_end}   final STT result; t_* = epoch ms (for silence gaps)
    set_speaker{turn_id, speaker} / suggest{turn_id} / force_speaker{speaker|null}
    ping{t} / stop
  server -> client:
    session, pong, turn, translation, suggestions_start, suggestion_partial, suggestion,
    suggestions_done, rate_limited, speaker_set, error, stopped
"""

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from . import db, llm
from .config import settings
from .profile import load_profile

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9']+")
SUGGESTION_MEMORY_S = 120  # how long shown suggestions count for the "is this me?" heuristic


def _words(s: str) -> list[str]:
    return _WORD.findall(s.lower())


# Function words carry no signal for "is the user reading a suggestion out loud?"
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "so",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "about",
        "as",
        "into",
        "than",
        "then",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "must",
        "shall",
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "what",
        "which",
        "who",
        "whom",
        "when",
        "where",
        "why",
        "how",
        "not",
        "no",
        "yes",
        "yeah",
        "just",
        "really",
        "very",
        "too",
        "also",
        "all",
        "any",
        "some",
        "more",
        "most",
        "much",
        "many",
        "one",
        "ok",
        "okay",
        "well",
        "oh",
        "um",
        "uh",
        "like",
        "get",
        "got",
        "go",
        "going",
        "gonna",
        "let",
        "i'm",
        "it's",
        "that's",
        "i've",
        "i'll",
        "you're",
        "we're",
        "don't",
    ]
)


def _content_words(s: str) -> set[str]:
    return {w for w in _words(s) if w not in _STOPWORDS and len(w) > 1}


_NEGATION = re.compile(r"\b(not|no|never|nothing|nobody)\b|n't\b")


def _norm(s: str) -> str:
    return " ".join(_words(s.replace("\u2019", "'")))


def material_change(fired: str, final: str) -> bool:
    """Is the final transcript different enough from the speculative text that the in-flight
    answer is wrong? Case, punctuation and contractions ("I am" / "I'm") don't count; extra
    or different words do (character similarity < 0.9), and so does a flipped negation."""
    a, b = _norm(fired), _norm(final)
    if a == b:
        return False
    if bool(_NEGATION.search(a)) != bool(_NEGATION.search(b)):
        return True
    return SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.9


@dataclass
class Utterance:
    """The utterance currently being spoken. Created by its first draft (speculative) or its
    final, closed by its final."""

    uid: str
    turn_id: int
    speaker: str
    base: str  # turn text before this utterance (when it continues an earlier turn)
    text: str
    fired_text: str | None = None  # text the current LLM call was fired with


class LiveSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.send_lock = asyncio.Lock()
        self.sid = ""
        self.ctx: llm.LiveContext | None = None
        self.warm_task: asyncio.Task | None = None
        # current turn
        self.turn_id: int | None = None
        self.turn_speaker = ""
        self.turn_en = ""
        self.turn_end_ms = 0.0
        self.utt: Utterance | None = None
        # help (translation + suggestions)
        self.help_task: asyncio.Task | None = None
        self.shown: list[tuple[float, set[str]]] = []
        self.force_speaker: str | None = None
        # latency instrumentation, keyed by client utterance id (see log_timing)
        self.timings: dict[str, dict[str, Any]] = {}

    async def send(self, msg: dict[str, Any]) -> None:
        async with self.send_lock:
            with contextlib.suppress(Exception):
                await self.ws.send_json(msg)

    # --- connection -------------------------------------------------------------

    async def run(self) -> None:
        await self.ws.accept()
        try:
            hello = await asyncio.wait_for(self.ws.receive_json(), timeout=15)
        except (TimeoutError, WebSocketDisconnect, ValueError):
            await self.ws.close(code=1002)
            return
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            await self.ws.close(code=1002)
            return

        resume = hello.get("session_id")
        if resume and db.session_exists(resume):
            self.sid, resumed = resume, True
            if last := db.turns_before(self.sid, 2**62, limit=1):
                self.turn_id, self.turn_speaker = last[0]["id"], last[0]["speaker"]
                self.turn_en = last[0]["text_en"]
        else:
            self.sid, resumed = db.create_session(), False
        self.ctx = llm.LiveContext(load_profile())  # constant prompt prefix for this session
        if settings.llm_configured:
            self.warm_task = asyncio.create_task(self.keep_warm())
        await self.send(
            {
                "type": "session",
                "session_id": self.sid,
                "resumed": resumed,
                "llm_configured": settings.llm_configured,
                "model": settings.gemini_model,
                "speculative_ms": settings.speculative_ms,
            }
        )
        log.info("Session %s %s", self.sid, "resumed" if resumed else "started")
        try:
            await self.receive_loop()
        except WebSocketDisconnect:
            pass
        finally:
            for t in (self.help_task, self.warm_task):
                if t:
                    t.cancel()
            log.info("Session %s connection closed", self.sid)

    async def receive_loop(self) -> None:
        while True:
            text = await self.ws.receive_text()
            try:
                cmd = json.loads(text)
            except ValueError:
                continue
            if not isinstance(cmd, dict):
                continue
            try:
                await self.dispatch(cmd)
            except (KeyError, TypeError, ValueError) as e:
                await self.send({"type": "error", "message": f"Bad message: {e}"})
            if cmd.get("type") == "stop":
                return

    async def dispatch(self, cmd: dict[str, Any]) -> None:
        kind = cmd.get("type")
        if kind in ("utterance", "draft"):
            now = llm.now_ms()
            final = kind == "utterance"
            uid = str(cmd.get("uid") or uuid.uuid4().hex[:8])
            text = str(cmd["text"])
            st = self.timings.setdefault(uid, {"text": text})
            st.setdefault("draft" if not final else "recv", now)
            if final:
                st["recv"], st["text"] = now, text
            while len(self.timings) > 50:
                self.timings.pop(next(iter(self.timings)))
            await self.on_text(
                uid,
                text,
                float(cmd.get("t_start") or now),
                float(cmd.get("t_end") or cmd.get("t_last_word") or now),
                final,
            )
        elif kind == "timing":
            if line := self.log_timing(cmd):
                await self.send({"type": "timing_line", "uid": cmd.get("uid"), "line": line})
        elif kind == "ping":
            await self.send({"type": "pong", "t": cmd.get("t"), "st": llm.now_ms()})
        elif kind == "set_speaker":
            await self.set_speaker(int(cmd["turn_id"]), cmd.get("speaker", "them"))
        elif kind == "suggest":
            self.schedule_help(int(cmd["turn_id"]))
        elif kind == "force_speaker":
            sp = cmd.get("speaker")
            self.force_speaker = sp if sp in ("me", "them") else None
        elif kind == "stop":
            db.end_session(self.sid)
            await self.send({"type": "stopped", "session_id": self.sid})
            await self.ws.close()

    async def keep_warm(self) -> None:
        """Keep the pooled HTTPS connection to Gemini open while the session is live, so no
        utterance pays for a fresh TCP + TLS handshake."""
        while True:
            await llm.warm_up()
            await asyncio.sleep(60)

    # --- turns ----------------------------------------------------------------

    def guess_speaker(self, text: str) -> str:
        """No diarization: if the utterance closely matches a suggestion we just showed, it's
        almost certainly the user reading it out. Otherwise assume the other person."""
        if self.force_speaker:
            return self.force_speaker
        uniq = _content_words(text)
        if len(uniq) >= 2:
            cutoff = time.time() - SUGGESTION_MEMORY_S
            self.shown = [(t, w) for t, w in self.shown if t >= cutoff]
            for _, sw in self.shown:
                if len(uniq & sw) / len(uniq) >= 0.6:
                    return "me"
        return "them"

    async def on_text(self, uid: str, text: str, t_start: float, t_end: float, final: bool) -> None:
        """Handles both speculative drafts (interim text stable for SPECULATIVE_MS) and finals.
        The LLM is fired on the first draft; the final keeps that answer unless the text
        changed materially, in which case the call is cancelled and fired again."""
        text = text.strip()
        if not text:
            return
        u = self.utt if self.utt and self.utt.uid == uid else None
        if u is None:
            # New utterance: place it in the current turn or start a new one.
            speaker = self.guess_speaker(text)
            new_turn = (
                self.turn_id is None
                or speaker != self.turn_speaker
                or t_start - self.turn_end_ms > settings.turn_gap_ms
            )
            if new_turn:
                self.turn_speaker, base = speaker, ""
                self.turn_id = db.add_turn(self.sid, speaker, text, "")
            else:
                base = self.turn_en
            u = self.utt = Utterance(uid, self.turn_id, speaker, base, text)
        u.text = text
        self.turn_en = f"{u.base} {text}".strip()
        db.update_turn(u.turn_id, self.turn_en, None)
        self.turn_end_ms = max(self.turn_end_ms, t_end)
        await self.send(
            {
                "type": "turn",
                "turn_id": u.turn_id,
                "speaker": u.speaker,
                "en": self.turn_en,
                "base": u.base,
                "uid": uid,
                "final": final,
            }
        )
        st = self.timings.get(uid, {})
        if u.speaker == "them":
            if u.fired_text is None:
                if final:
                    st.setdefault("spec", "none")
                self.fire(u, text)
            elif material_change(u.fired_text, text):
                if final:
                    st["spec"] = "miss"
                self.fire(u, text)
            elif final:
                st.setdefault("spec", "hit")
        elif self.help_task and not self.help_task.done():
            self.help_task.cancel()  # user is answering; stop generating
        if final:
            self.utt = None

    def fire(self, u: Utterance, text: str) -> None:
        u.fired_text = text
        self.schedule_help(u.turn_id, u.uid)

    async def set_speaker(self, turn_id: int, speaker: str) -> None:
        if speaker not in ("me", "them"):
            return
        db.set_turn_speaker(turn_id, speaker)
        if turn_id == self.turn_id:
            self.turn_speaker = speaker
        await self.send({"type": "speaker_set", "turn_id": turn_id, "speaker": speaker})
        if speaker == "them":
            self.schedule_help(turn_id)

    # --- translation + suggestions (one Gemini call) -----------------------------

    def schedule_help(self, turn_id: int, uid: str = "") -> None:
        if self.help_task and not self.help_task.done():
            self.help_task.cancel()
        self.help_task = asyncio.create_task(self.run_help(turn_id, time.monotonic(), uid))

    async def run_help(self, turn_id: int, t0: float, uid: str = "") -> None:
        stamps = self.timings.get(uid)
        if stamps is not None:  # a re-fire measures the call that actually answered
            for k in (
                "c",
                "d",
                "d_gemini",
                "d_groq",
                "h",
                "tr_srv",
                "s1_srv",
                "s2_srv",
                "kind",
                "prov",
                "hedge",
            ):
                stamps.pop(k, None)
        if not settings.llm_configured:
            await self.send({"type": "error", "message": "GEMINI_API_KEY is not set in .env"})
            return
        turn = db.get_turn(turn_id)
        if not turn or not turn["text_en"].strip():
            return
        batch = uuid.uuid4().hex[:8]
        history = db.turns_before(self.sid, turn_id)
        await self.send(
            {"type": "suggestions_start", "batch": batch, "turn_id": turn_id, "uid": uid}
        )

        async def on_wait(seconds: float) -> None:
            await self.send({"type": "rate_limited", "retry_in": seconds, "gave_up": False})

        first_ms: int | None = None
        count = 0
        try:
            async for item in llm.stream_reply_help(
                self.ctx, history, turn["text_en"], on_wait, stamps
            ):
                if first_ms is None:
                    first_ms = int((time.monotonic() - t0) * 1000)
                # Send first, persist second: the UI must not wait on the SQLite commit.
                if item["type"] == "kind":
                    await self.send({"type": "kind", "batch": batch, "kind": item["kind"]})
                    if stamps is not None:
                        stamps["kind"] = item["kind"]
                elif item["type"] == "translation":
                    await self.send({"type": "translation", "turn_id": turn_id, "vi": item["vi"]})
                    if stamps is not None:
                        stamps.setdefault("tr_srv", llm.now_ms())
                    db.update_turn(turn_id, None, item["vi"])
                else:
                    await self.send(
                        {
                            "type": "suggestion",
                            "batch": batch,
                            "uid": uid,
                            "index": item["index"],
                            "en": item["en"],
                            "vi": item["vi"],
                            "tone": item["tone"],
                            "long": item.get("long", False),
                            "provider": item.get("provider", "gemini"),
                        }
                    )
                    if stamps is not None:
                        stamps.setdefault("s1_srv", llm.now_ms())
                        if item["index"] == 1:
                            stamps["s2_srv"] = llm.now_ms()
                    # One entry per part: a full answer is long enough to contain most of
                    # any sentence's words, but the user reads it out part by part.
                    for part in item["en"].split("\n"):
                        if words := _content_words(part):
                            self.shown.append((time.time(), words))
                    count += 1
                    db.add_suggestion(
                        self.sid, turn_id, batch, item["index"], item["en"], item["vi"],
                        item["tone"], first_ms,
                    )  # fmt: skip
        except asyncio.CancelledError:
            await self.send({"type": "suggestions_done", "batch": batch, "cancelled": True})
            raise
        except llm.RateLimited as e:
            await self.send({"type": "rate_limited", "retry_in": e.retry_in, "gave_up": True})
        except Exception as e:  # noqa: BLE001 - surface any provider error to the UI
            log.warning("LLM error: %s", e)
            await self.send({"type": "error", "message": f"LLM error: {e}"})
        await self.send(
            {
                "type": "suggestions_done",
                "batch": batch,
                "count": count,
                "first_ms": first_ms,
                "total_ms": int((time.monotonic() - t0) * 1000),
            }
        )

    # --- latency instrumentation ----------------------------------------------------

    def log_timing(self, cmd: dict[str, Any]) -> str | None:
        """Client reports its stamps (already converted to server clock):
        a = last interim change (~last spoken word), b = STT final fired,
        e = translation rendered, f = first suggestion rendered.
        Server stamps: recv, c = LLM request sent, d = first token."""
        st = self.timings.get(str(cmd.get("uid") or ""))
        if st is None:
            return None
        for k in ("a", "b", "e", "f"):
            if cmd.get(k) is not None:
                st[k] = cmd[k]
        a = st.get("a") or st.get("b") or st["recv"]

        def rel(k: str) -> str:
            v = st.get(k)
            return f"{v - a:+6.0f}" if isinstance(v, int | float) else "     -"

        total = f"{st['f'] - a:.0f}ms" if st.get("f") else "-"
        b_to_f = f"{st['f'] - st['b']:.0f}ms" if st.get("f") and st.get("b") else "-"
        text = st["text"] if len(st["text"]) <= 40 else st["text"][:37] + "..."
        hedge = st.get("hedge")
        line = (
            f"TIMING {str(cmd.get('uid'))[:8]} {chr(34) + text + chr(34):<42} | "
            f"a last_word {rel('a')} | draft {rel('draft')} | b final {rel('b')} | "
            f"c llm_req {rel('c')} | d 1st_token {rel('d')} | e translation {rel('e')} | "
            f"f 1st_sugg {rel('f')} | 2nd_sugg(srv) {rel('s2_srv')} | "
            f"total a->f {total} (b->f {b_to_f}) spec={st.get('spec', '-')} "
            f"kind={st.get('kind', '-')} prov={st.get('prov', '-')} "
            f"hedge={'yes(' + hedge + ' ' + rel('h').strip() + ')' if hedge else 'no'}"
        )
        log.info(line)
        return line
