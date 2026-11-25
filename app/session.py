"""One live WebSocket connection: audio -> Azure Speech -> transcript turns -> LLM suggestions.

Wire protocol (JSON text frames, plus binary frames = PCM16 mono 16 kHz audio):
  client -> server: hello{session_id?}, ping{t}, set_speaker{turn_id, speaker},
                    suggest{turn_id}, force_speaker{speaker: null|'me'|'them'}, stop
  server -> client: session, pong, status, partial, turn, suggestions_start,
                    suggestion_partial, suggestion, suggestions_done, error, stopped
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
from .speech import SpeechEvent, TranslationStream

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9']+")
SUGGESTION_MEMORY_S = 120  # how long shown suggestions count for the "is this me?" heuristic


def _words(s: str) -> list[str]:
    return _WORD.findall(s.lower())


class LiveSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.loop = asyncio.get_running_loop()
        self.events: asyncio.Queue[SpeechEvent] = asyncio.Queue()
        self.send_lock = asyncio.Lock()
        self.sid: str = ""
        self.profile: dict[str, Any] = {}
        self.stream: TranslationStream | None = None
        self.generation = 0
        self.restart_task: asyncio.Task | None = None
        self.restart_attempts = 0
        self.closing = False
        # current turn
        self.turn_id: int | None = None
        self.turn_speaker = ""
        self.turn_en = ""
        self.turn_vi = ""
        self.turn_end_ms = 0
        self.turn_generation = -1
        # suggestions
        self.suggest_task: asyncio.Task | None = None
        self.shown: list[tuple[float, set[str]]] = []
        self.force_speaker: str | None = None

    # --- plumbing -----------------------------------------------------------

    async def send(self, msg: dict[str, Any]) -> None:
        async with self.send_lock:
            with contextlib.suppress(Exception):
                await self.ws.send_json(msg)

    async def run(self) -> None:
        await self.ws.accept()
        try:
            hello = await asyncio.wait_for(self.ws.receive_json(), timeout=15)
        except (TimeoutError, WebSocketDisconnect, ValueError):
            await self.ws.close(code=1002)
            return
        if hello.get("type") != "hello":
            await self.ws.close(code=1002)
            return

        resume = hello.get("session_id")
        if resume and db.session_exists(resume):
            self.sid, resumed = resume, True
        else:
            self.sid, resumed = db.create_session(), False
        self.profile = load_profile()
        await self.send(
            {
                "type": "session",
                "session_id": self.sid,
                "resumed": resumed,
                "speech_configured": settings.speech_configured,
                "openai_configured": settings.openai_configured,
            }
        )
        log.info("Session %s %s", self.sid, "resumed" if resumed else "started")

        if settings.speech_configured:
            await self.start_recognizer()
        else:
            await self.send(
                {
                    "type": "status",
                    "speech": "unconfigured",
                    "detail": "AZURE_SPEECH_KEY / AZURE_SPEECH_REGION missing in .env",
                }
            )

        consumer = asyncio.create_task(self.consume_events())
        try:
            await self.receive_loop()
        finally:
            self.closing = True
            consumer.cancel()
            for t in (self.suggest_task, self.restart_task):
                if t:
                    t.cancel()
            if self.stream:
                await self.stream.stop()
            log.info("Session %s connection closed", self.sid)

    async def receive_loop(self) -> None:
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if (data := msg.get("bytes")) is not None:
                if self.stream:
                    self.stream.write(data)
                continue
            if (text := msg.get("text")) is None:
                continue
            try:
                cmd = json.loads(text)
            except ValueError:
                continue
            kind = cmd.get("type")
            if kind == "ping":
                await self.send({"type": "pong", "t": cmd.get("t")})
            elif kind == "set_speaker":
                await self.set_speaker(int(cmd["turn_id"]), cmd.get("speaker", "them"))
            elif kind == "suggest":
                self.schedule_suggestions(int(cmd["turn_id"]), time.monotonic())
            elif kind == "force_speaker":
                sp = cmd.get("speaker")
                self.force_speaker = sp if sp in ("me", "them") else None
            elif kind == "stop":
                db.end_session(self.sid)
                await self.send({"type": "stopped", "session_id": self.sid})
                await self.ws.close()
                return

    # --- recognizer lifecycle -----------------------------------------------

    async def start_recognizer(self) -> None:
        self.generation += 1
        stream = TranslationStream(self.loop, self.events, self.generation)
        try:
            await stream.start()
        except Exception as e:  # noqa: BLE001
            log.warning("Recognizer start failed: %s", e)
            await self.send({"type": "status", "speech": "error", "detail": str(e)})
            self.schedule_restart()
            return
        self.stream = stream
        self.restart_attempts = 0
        await self.send({"type": "status", "speech": "listening"})

    def schedule_restart(self) -> None:
        if self.closing or (self.restart_task and not self.restart_task.done()):
            return

        async def restart() -> None:
            delay = min(10, 2**self.restart_attempts)
            self.restart_attempts += 1
            await self.send({"type": "status", "speech": "restarting", "retry_in": delay})
            old, self.stream = self.stream, None
            if old:
                await old.stop()
            await asyncio.sleep(delay)
            if not self.closing:
                await self.start_recognizer()

        self.restart_task = asyncio.create_task(restart())

    async def consume_events(self) -> None:
        while True:
            ev = await self.events.get()
            if ev.generation != self.generation:
                continue  # stale event from a recognizer we replaced
            try:
                if ev.kind == "partial":
                    await self.send({"type": "partial", "en": ev.en, "vi": ev.vi})
                elif ev.kind == "final":
                    await self.on_final(ev)
                elif ev.kind in ("error", "stopped"):
                    await self.send({"type": "status", "speech": "error", "detail": ev.detail})
                    self.schedule_restart()
            except Exception:
                log.exception("Error handling speech event")

    # --- turns ----------------------------------------------------------------

    def guess_speaker(self, text: str) -> str:
        """No diarization: if what was just said closely matches a suggestion we showed,
        it's almost certainly the user reading it out. Otherwise assume the other person."""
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

    async def on_final(self, ev: SpeechEvent) -> None:
        t_final = time.monotonic()
        speaker = self.guess_speaker(ev.en)
        new_turn = (
            self.turn_id is None
            or ev.generation != self.turn_generation
            or speaker != self.turn_speaker
            or ev.start_ms - self.turn_end_ms > settings.turn_gap_ms
        )
        if new_turn:
            self.turn_en, self.turn_vi, self.turn_speaker = ev.en, ev.vi, speaker
            self.turn_id = db.add_turn(self.sid, speaker, ev.en, ev.vi)
        else:
            self.turn_en = f"{self.turn_en} {ev.en}".strip()
            self.turn_vi = f"{self.turn_vi} {ev.vi}".strip()
            db.update_turn(self.turn_id, self.turn_en, self.turn_vi)
        self.turn_end_ms, self.turn_generation = ev.end_ms, ev.generation
        await self.send(
            {
                "type": "turn",
                "turn_id": self.turn_id,
                "speaker": speaker,
                "en": self.turn_en,
                "vi": self.turn_vi,
                "new": new_turn,
            }
        )
        if speaker == "them":
            self.schedule_suggestions(self.turn_id, t_final)
        elif self.suggest_task and not self.suggest_task.done():
            self.suggest_task.cancel()  # user is answering; stop generating

    async def set_speaker(self, turn_id: int, speaker: str) -> None:
        if speaker not in ("me", "them"):
            return
        db.set_turn_speaker(turn_id, speaker)
        if turn_id == self.turn_id:
            self.turn_speaker = speaker
        await self.send({"type": "speaker_set", "turn_id": turn_id, "speaker": speaker})
        if speaker == "them":
            self.schedule_suggestions(turn_id, time.monotonic())

    # --- suggestions ------------------------------------------------------------

    def schedule_suggestions(self, turn_id: int, t0: float) -> None:
        if self.suggest_task and not self.suggest_task.done():
            self.suggest_task.cancel()
        self.suggest_task = asyncio.create_task(self.run_suggestions(turn_id, t0))

    async def run_suggestions(self, turn_id: int, t0: float) -> None:
        batch = uuid.uuid4().hex[:8]
        if not settings.openai_configured:
            await self.send({"type": "error", "message": "Azure OpenAI is not configured in .env"})
            return
        turn = db.get_turn(turn_id)
        if not turn or not turn["text_en"].strip():
            return
        history = db.turns_before(self.sid, turn_id)
        await self.send({"type": "suggestions_start", "batch": batch, "turn_id": turn_id})
        first_ms: int | None = None
        count = 0
        try:
            async for item in llm.stream_suggestions(self.profile, history, turn["text_en"]):
                if first_ms is None:
                    first_ms = int((time.monotonic() - t0) * 1000)
                if item["type"] == "partial":
                    await self.send(
                        {
                            "type": "suggestion_partial",
                            "batch": batch,
                            "index": item["index"],
                            "en": item["en"],
                        }
                    )
                    continue
                sug_id = db.add_suggestion(
                    self.sid, turn_id, batch, item["index"], item["en"], item["vi"],
                    item["tone"], first_ms,
                )  # fmt: skip
                self.shown.append((time.time(), set(_words(item["en"]))))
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
        except Exception as e:  # noqa: BLE001
            log.warning("Suggestion error: %s", e)
            await self.send({"type": "error", "message": f"Suggestion failed: {e}"})
        await self.send(
            {
                "type": "suggestions_done",
                "batch": batch,
                "count": count,
                "first_ms": first_ms,
                "total_ms": int((time.monotonic() - t0) * 1000),
            }
        )
