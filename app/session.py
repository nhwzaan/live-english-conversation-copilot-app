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


class LiveSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.send_lock = asyncio.Lock()
        self.sid = ""
        self.profile: dict[str, Any] = {}
        # current turn
        self.turn_id: int | None = None
        self.turn_speaker = ""
        self.turn_en = ""
        self.turn_end_ms = 0.0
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
        self.profile = load_profile()
        await self.send(
            {
                "type": "session",
                "session_id": self.sid,
                "resumed": resumed,
                "llm_configured": settings.llm_configured,
                "model": settings.gemini_model,
            }
        )
        log.info("Session %s %s", self.sid, "resumed" if resumed else "started")
        try:
            await self.receive_loop()
        except WebSocketDisconnect:
            pass
        finally:
            if self.help_task:
                self.help_task.cancel()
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
        if kind == "utterance":
            now = llm.now_ms()
            uid = str(cmd.get("uid") or "")
            if uid:
                self.timings[uid] = {"text": str(cmd["text"]), "recv": now}
                while len(self.timings) > 50:
                    self.timings.pop(next(iter(self.timings)))
            await self.on_utterance(
                str(cmd["text"]),
                float(cmd.get("t_start") or now),
                float(cmd.get("t_end") or now),
                uid,
            )
        elif kind == "timing":
            self.log_timing(cmd)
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

    # --- turns ----------------------------------------------------------------

    def guess_speaker(self, text: str) -> str:
        """No diarization: if the utterance closely matches a suggestion we just showed, it's
        almost certainly the user reading it out. Otherwise assume the other person."""
        if self.force_speaker:
            return self.force_speaker
        words = _words(text)
        if len(words) >= 3:
            cutoff = time.time() - SUGGESTION_MEMORY_S
            self.shown = [(t, w) for t, w in self.shown if t >= cutoff]
            uniq = set(words)
            for _, sw in self.shown:
                if len(uniq & sw) / len(uniq) >= 0.6:
                    return "me"
        return "them"

    async def on_utterance(self, text: str, t_start: float, t_end: float, uid: str = "") -> None:
        text = text.strip()
        if not text:
            return
        speaker = self.guess_speaker(text)
        new_turn = (
            self.turn_id is None
            or speaker != self.turn_speaker
            or t_start - self.turn_end_ms > settings.turn_gap_ms
        )
        if new_turn:
            self.turn_en, self.turn_speaker = text, speaker
            self.turn_id = db.add_turn(self.sid, speaker, text, "")
        else:
            self.turn_en = f"{self.turn_en} {text}"
            db.update_turn(self.turn_id, self.turn_en, None)
        self.turn_end_ms = t_end
        await self.send(
            {
                "type": "turn",
                "turn_id": self.turn_id,
                "speaker": speaker,
                "en": self.turn_en,
                "new": new_turn,
            }
        )
        if speaker == "them":
            self.schedule_help(self.turn_id, uid)
        elif self.help_task and not self.help_task.done():
            self.help_task.cancel()  # user is answering; stop generating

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
                self.profile, history, turn["text_en"], on_wait, stamps
            ):
                if first_ms is None:
                    first_ms = int((time.monotonic() - t0) * 1000)
                kind = item["type"]
                if kind in ("translation", "translation_partial"):
                    if kind == "translation":
                        db.update_turn(turn_id, None, item["vi"])
                        if stamps is not None:
                            stamps.setdefault("tr_srv", llm.now_ms())
                    await self.send(
                        {
                            "type": "translation",
                            "turn_id": turn_id,
                            "vi": item["vi"],
                            "partial": kind == "translation_partial",
                        }
                    )
                elif kind == "partial":
                    await self.send(
                        {
                            "type": "suggestion_partial",
                            "batch": batch,
                            "index": item["index"],
                            "en": item["en"],
                        }
                    )
                else:
                    sug_id = db.add_suggestion(
                        self.sid, turn_id, batch, item["index"], item["en"], item["vi"],
                        item["tone"], first_ms,
                    )  # fmt: skip
                    self.shown.append((time.time(), set(_words(item["en"]))))
                    if stamps is not None:
                        stamps.setdefault("s1_srv", llm.now_ms())
                    count += 1
                    await self.send(
                        {
                            "type": "suggestion",
                            "batch": batch,
                            "id": sug_id,
                            "index": item["index"],
                            "en": item["en"],
                            "vi": item["vi"],
                            "tone": item["tone"],
                        }
                    )
        except asyncio.CancelledError:
            await self.send({"type": "suggestions_done", "batch": batch, "cancelled": True})
            raise
        except llm.RateLimited as e:
            await self.send({"type": "rate_limited", "retry_in": e.retry_in, "gave_up": True})
        except Exception as e:  # noqa: BLE001 - surface any provider error to the UI
            log.warning("Gemini error: %s", e)
            await self.send({"type": "error", "message": f"Gemini error: {e}"})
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

    def log_timing(self, cmd: dict[str, Any]) -> None:
        """Client reports its stamps (already converted to server clock):
        a = last interim change (~last spoken word), b = STT final fired,
        e = translation rendered, f = first suggestion rendered.
        Server stamps: recv, c = LLM request sent, d = first token."""
        st = self.timings.get(str(cmd.get("uid") or ""))
        if st is None:
            return
        for k in ("a", "b", "e", "f", "spec"):
            if cmd.get(k) is not None:
                st[k] = cmd[k]
        a = st.get("a") or st.get("b") or st["recv"]

        def rel(k: str) -> str:
            v = st.get(k)
            return f"{v - a:+6.0f}" if isinstance(v, int | float) else "     -"

        total = f"{st['f'] - a:.0f}ms" if st.get("f") else "-"
        b_to_f = f"{st['f'] - st['b']:.0f}ms" if st.get("f") and st.get("b") else "-"
        text = st["text"] if len(st["text"]) <= 40 else st["text"][:37] + "..."
        log.info(
            "TIMING %s %-42s | a last_word %s | b final %s | recv %s | c llm_req %s | "
            "d 1st_token %s | e translation %s | f 1st_sugg %s | total a->f %s (b->f %s)%s",
            str(cmd.get("uid"))[:8], f'"{text}"', rel("a"), rel("b"), rel("recv"), rel("c"),
            rel("d"), rel("e"), rel("f"), total, b_to_f,
            f" spec={st['spec']}" if st.get("spec") else "",
        )  # fmt: skip
