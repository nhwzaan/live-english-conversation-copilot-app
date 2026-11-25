"""Gemini: one streamed call per utterance (translation + reply suggestions), and summaries.

The live call answers in a plain line format so each line can be rendered the moment it
completes, with the translation first:
    T: <Vietnamese translation of what they said>
    S1: <reply> | <Vietnamese meaning> | <casual|neutral|formal>
    S2: <reply> | <Vietnamese meaning> | <tone>
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

from .config import settings
from .profile import profile_as_text

log = logging.getLogger(__name__)

MAX_SUGGESTIONS = 2
LIVE_MAX_OUTPUT_TOKENS = 220  # T line + 2 short suggestions with Vietnamese, plus slack
HISTORY_TURNS = 8


def now_ms() -> float:
    return time.time() * 1000


_client: genai.Client | None = None
_thinking_supported = True  # flipped off if the model rejects thinking_config entirely
# Lowest thinking levels to try for "off" on Gemini 3.x; some models reject MINIMAL
# ("Thinking level MINIMAL is not supported for this model"), so step up one on rejection.
_OFF_LADDER = ("minimal", "low")
_off_rung = 0


def client() -> genai.Client:
    """One process-wide client = one pooled HTTPS connection to Gemini. httpx's default
    keep-alive (5 s) would drop it between utterances, so keep idle connections longer."""
    global _client
    if _client is None:
        http = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(keepalive_expiry=120.0, max_keepalive_connections=4),
        )
        _client = genai.Client(
            api_key=settings.gemini_key,
            http_options=types.HttpOptions(httpx_async_client=http),
        )
    return _client


async def warm_up() -> None:
    """Open (or refresh) the TLS connection before the first utterance. models.get is a
    metadata call, not a generation request."""
    try:
        t0 = time.perf_counter()
        await client().aio.models.get(model=settings.gemini_model)
        log.info("Gemini connection warm (%.0f ms)", (time.perf_counter() - t0) * 1000)
    except Exception as e:  # noqa: BLE001 - warm-up is best effort
        log.warning("Gemini warm-up failed: %s", e)


class RateLimited(Exception):
    def __init__(self, retry_in: float | None):
        super().__init__("Gemini rate limit")
        self.retry_in = retry_in


def _thinking_config(level: str) -> types.ThinkingConfig | None:
    """level: "off" | "minimal" | "low" | ... | "" / "default" (model's own setting).
    Gemini 2.x: thinking_budget=0 turns thinking off. Gemini 3.x can't fully disable it, so
    "off" maps to the lowest level, "minimal"."""
    level = level.strip().lower()
    if not _thinking_supported or level in ("", "default"):
        return None
    if settings.gemini_model.startswith("gemini-2"):
        return types.ThinkingConfig(thinking_budget=0 if level in ("off", "minimal") else None)
    if level in ("off", "minimal"):
        level = _OFF_LADDER[_off_rung]
    return types.ThinkingConfig(thinking_level=level)


def _config(system: str, thinking: str, **kw: Any) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system, thinking_config=_thinking_config(thinking), **kw
    )


def _retry_delay(e: errors.APIError) -> float | None:
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)s", str(e), re.I)
    return float(m.group(1)) if m else None


async def _with_retries(
    make: Callable[[], Awaitable[Any]],
    on_wait: Callable[[float], Awaitable[None]] | None = None,
    attempts: int = 3,
) -> Any:
    """Free tier returns 429 often. Retry briefly with backoff; give up quickly because a
    suggestion that arrives 20 s late is useless in a live conversation."""
    global _thinking_supported, _off_rung
    for i in range(attempts + len(_OFF_LADDER)):
        try:
            return await make()
        except errors.APIError as e:
            if e.code == 400 and _thinking_supported and "think" in str(e).lower():
                if _off_rung + 1 < len(_OFF_LADDER):
                    _off_rung += 1
                    log.info("Model rejected thinking level; trying %s", _OFF_LADDER[_off_rung])
                else:
                    _thinking_supported = False
                    log.info("Model rejected thinking_config; retrying without it")
                continue
            if e.code == 429 or (e.code and e.code >= 500):
                hinted = _retry_delay(e)
                if i >= attempts - 1 or (hinted and hinted > 8):
                    if e.code == 429:
                        raise RateLimited(hinted) from e
                    raise
                wait = min(hinted or 1.0 * 2**i, 8)
                log.warning("Gemini %s, retrying in %.1fs", e.code, wait)
                if on_wait:
                    await on_wait(wait)
                await asyncio.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


# --------------------------------------------------------------------------- live


LIVE_SYSTEM = """You are a live conversation copilot for a Vietnamese speaker in a real-time \
spoken English conversation (in person or on a Teams call). The other person just finished \
an utterance. Respond FAST.

About the user:
{profile}

1. Translate what they just said into natural Vietnamese (meaning, not word-for-word).
2. Suggest exactly 2 replies the user can SAY OUT LOUD right now:
- Natural, spoken, conversational English a fluent colleague would say. Short: one \
sentence, rarely two. No textbook phrasing, no stiff formality, no emoji.
- The two must differ meaningfully (e.g. answer/agree vs. follow-up question or polite \
push-back). Avoid the user's overused phrases. Prefer grammar the user can say easily.
- If they asked a question, the first reply answers it directly (use a placeholder like \
"[day]" only if you truly cannot know the fact).

Output EXACTLY these 3 lines and nothing else (no markdown, no blank lines, no quotes):
T: <Vietnamese translation>
S1: <English reply> | <short Vietnamese meaning> | <casual|neutral|formal>
S2: <English reply> | <short Vietnamese meaning> | <casual|neutral|formal>"""


class LiveContext:
    """Per-session constant prefix: system prompt (incl. profile) and request config are
    built once and reused byte-identical for every call, so only the transcript changes.
    (Gemini caches repeated prefixes implicitly once they pass the model's minimum size.)"""

    def __init__(self, profile: dict[str, Any]):
        self.system = LIVE_SYSTEM.format(profile=profile_as_text(profile))
        self._cfg: dict[tuple, types.GenerateContentConfig] = {}

    @property
    def config(self) -> types.GenerateContentConfig:
        key = (_thinking_supported, _off_rung)
        if key not in self._cfg:  # rebuilt only if the model rejects a thinking level
            self._cfg[key] = _config(
                self.system,
                "off",  # translate + suggest needs no reasoning; thinking = pure latency
                temperature=0.7,
                max_output_tokens=LIVE_MAX_OUTPUT_TOKENS,
            )
        return self._cfg[key]


def _transcript_text(turns: list[dict[str, Any]]) -> str:
    who = {"them": "Them", "me": "Me (user)"}
    return "\n".join(f"{who.get(t['speaker'], t['speaker'])}: {t['text_en']}" for t in turns)


_T_LINE = re.compile(r"^\W*T\W*:\s*(.+)$", re.I)
_S_LINE = re.compile(r"^\W*S\s*\d\W*:\s*(.+)$", re.I)
_TONES = ("casual", "neutral", "formal")


def parse_line(line: str) -> dict[str, Any] | None:
    line = line.strip().replace("**", "")
    if not line:
        return None
    if m := _T_LINE.match(line):
        return {"type": "translation", "vi": m.group(1).strip()}
    if m := _S_LINE.match(line):
        parts = [p.strip() for p in m.group(1).split("|")]
        en = parts[0].strip('"')
        if not en:
            return None
        vi = parts[1] if len(parts) > 1 else ""
        tone = parts[2].lower().strip(" .") if len(parts) > 2 else "neutral"
        tone = tone if tone in _TONES else "neutral"
        return {"type": "suggestion", "en": en, "vi": vi, "tone": tone}
    return None


async def stream_reply_help(
    ctx: LiveContext,
    history: list[dict[str, Any]],
    utterance: str,
    on_wait: Callable[[float], Awaitable[None]] | None = None,
    stamps: dict[str, float] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yields {'type': 'translation', 'vi'} then {'type': 'suggestion', 'index', 'en', 'vi',
    'tone'} x2, each as soon as its line is complete."""
    prompt = (
        f"Conversation so far (most recent last):\n"
        f"{_transcript_text(history[-HISTORY_TURNS:]) or '(start)'}\n\n"
        f'They just said: "{utterance}"'
    )

    async def open_stream() -> tuple[AsyncIterator[Any], Any]:
        # Errors (e.g. 429) can surface on the first chunk, so pull it inside the retry.
        if stamps is not None:
            stamps["c"] = now_ms()  # (c) LLM request sent (last attempt wins)
        it = aiter(
            await client().aio.models.generate_content_stream(
                model=settings.gemini_model, contents=prompt, config=ctx.config
            )
        )
        try:
            first = await anext(it)
        except StopAsyncIteration:
            first = None
        return it, first

    stream, first = await _with_retries(open_stream, on_wait)

    async def chunks() -> AsyncIterator[Any]:
        if first is not None:
            yield first
        async for c in stream:
            yield c

    buf, index = "", 0

    def emit(p: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal index
        if p["type"] == "suggestion":
            if index >= MAX_SUGGESTIONS:
                return None
            p["index"] = index
            index += 1
        return p

    async for chunk in chunks():
        delta = chunk.text or ""
        if not delta:
            continue
        if stamps is not None and "d" not in stamps:
            stamps["d"] = now_ms()  # (d) first token received
        buf += delta
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if (p := parse_line(line)) and (p := emit(p)):
                yield p
        if index >= MAX_SUGGESTIONS:
            return  # all we need; drop any trailing output
    if (p := parse_line(buf)) and (p := emit(p)):
        yield p


# --------------------------------------------------------------------------- summary

SUMMARY_SYSTEM = """You are an English coach for a Vietnamese speaker. You get the transcript of \
a real spoken conversation they had in English (speaker labels come from a simple heuristic \
and may be wrong), plus the replies an assistant suggested during the call. Help them learn.

About the user:
{profile}

Return a JSON object with exactly these keys:
{{
  "overview": "2-3 sentence summary of the conversation, in Vietnamese",
  "vocab": [{{"term": "English word/phrase that came up and is worth learning",
             "vi": "Vietnamese meaning", "example": "short example sentence from or like \
the conversation"}}],
  "comparisons": [{{"said": "what the user actually said (verbatim from transcript)",
                   "suggested": "the closest suggestion they were shown, or empty",
                   "better": "a natural improved version of what they said",
                   "note_vi": "short feedback in Vietnamese, focus on grammar weak points and \
naturalness"}}],
  "tips": ["2-4 short, specific tips in Vietnamese for next time"]
}}
Vocab: 5-12 items, skip basic words the user surely knows. Comparisons: one per user turn \
that has real content (max 10)."""


async def summarize_session(profile: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
    lines = []
    for t in session["turns"]:
        if not t["text_en"].strip():
            continue
        lines.append(f"{'Me' if t['speaker'] == 'me' else 'Them'}: {t['text_en']}")
        for g in t.get("suggestions", []):
            lines.append(f"    [suggested reply ({g['tone']})]: {g['en']}")
    resp = await _with_retries(
        lambda: client().aio.models.generate_content(
            model=settings.gemini_model,
            contents="Transcript:\n" + "\n".join(lines),
            config=_config(
                SUMMARY_SYSTEM.format(profile=profile_as_text(profile)),
                settings.gemini_thinking_level,
                temperature=0.3,
                response_mime_type="application/json",
            ),
        )
    )
    return json.loads(resp.text or "{}")
