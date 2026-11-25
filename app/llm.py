"""Gemini: one streamed call per utterance (translation + reply suggestions), and summaries.

The model answers in JSON Lines so we can forward each piece the moment its line completes:
    {"translation": "<Vietnamese translation of what they said>"}
    {"en": "...", "vi": "...", "tone": "casual"}   x 2-3
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from google import genai
from google.genai import errors, types

from .config import settings
from .profile import profile_as_text

log = logging.getLogger(__name__)


def now_ms() -> float:
    return time.time() * 1000


_client: genai.Client | None = None
_thinking_supported = True  # flipped off if the model rejects thinking_config


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_key)
    return _client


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
    return types.ThinkingConfig(thinking_level="minimal" if level == "off" else level)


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
    global _thinking_supported
    for i in range(attempts):
        try:
            return await make()
        except errors.APIError as e:
            if e.code == 400 and _thinking_supported and "think" in str(e).lower():
                log.info("Model rejected thinking_config; retrying without it")
                _thinking_supported = False
                continue
            if e.code == 429 or (e.code and e.code >= 500):
                hinted = _retry_delay(e)
                if i == attempts - 1 or (hinted and hinted > 8):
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
an utterance. Do two things, fast.

About the user:
{profile}

1. Translate what they just said into natural Vietnamese (meaning, not word-for-word).
2. Suggest replies the user can SAY OUT LOUD right now:
- Exactly 3 replies (2 if the utterance is trivial like "thanks" or "bye").
- Natural, spoken, conversational English a fluent colleague would say. Short: usually 1 \
sentence, max 2. No textbook phrasing, no stiff formality, no emoji.
- Meaningfully different (e.g. agree / ask a follow-up / give an update or politely push back).
- Avoid the user's overused phrases. Prefer grammar the user can say easily.
- If they asked a question, at least one reply answers it directly (use a placeholder like \
"[day]" only if you truly cannot know the fact).
- "vi" is a short natural Vietnamese meaning; "tone" is one of casual, neutral, formal.

Output ONLY JSON Lines (one JSON object per line, no code fences, no other text):
{{"translation": "..."}}
{{"en": "...", "vi": "...", "tone": "casual"}}
{{"en": "...", "vi": "...", "tone": "neutral"}}
{{"en": "...", "vi": "...", "tone": "formal"}}"""


def _transcript_text(turns: list[dict[str, Any]]) -> str:
    who = {"them": "Them", "me": "Me (user)"}
    return "\n".join(f"{who.get(t['speaker'], t['speaker'])}: {t['text_en']}" for t in turns)


_PARTIAL = re.compile(r'"(en|translation)"\s*:\s*"((?:[^"\\]|\\.)*)')


def _unescape(s: str) -> str:
    try:
        return json.loads(f'"{s}"')
    except json.JSONDecodeError:
        return s.replace('\\"', '"')


def _parse_line(line: str) -> dict[str, Any] | None:
    line = line.strip().strip(",").removeprefix("```json").strip("`").strip()
    if not line.startswith("{"):
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    if "translation" in obj:
        return {"type": "translation", "vi": str(obj["translation"]).strip()}
    en = str(obj.get("en", "")).strip()
    if not en:
        return None
    tone = str(obj.get("tone", "neutral")).lower()
    if tone not in ("casual", "neutral", "formal"):
        tone = "neutral"
    return {"type": "suggestion", "en": en, "vi": str(obj.get("vi", "")).strip(), "tone": tone}


async def stream_reply_help(
    profile: dict[str, Any],
    history: list[dict[str, Any]],
    utterance: str,
    on_wait: Callable[[float], Awaitable[None]] | None = None,
    stamps: dict[str, float] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yields, as they stream in:
    {'type': 'translation_partial', 'vi'} / {'type': 'translation', 'vi'}
    {'type': 'partial', 'index', 'en'} / {'type': 'suggestion', 'index', 'en', 'vi', 'tone'}"""
    prompt = (
        f"Conversation so far (most recent last):\n{_transcript_text(history) or '(start)'}\n\n"
        f'They just said: "{utterance}"'
    )

    async def open_stream() -> tuple[AsyncIterator[Any], Any]:
        # Errors (e.g. 429) can surface on the first chunk, so pull it inside the retry.
        if stamps is not None:
            stamps["c"] = now_ms()  # (c) LLM request sent (last attempt wins)
        it = await client().aio.models.generate_content_stream(
            model=settings.gemini_model,
            contents=prompt,
            config=_config(
                LIVE_SYSTEM.format(profile=profile_as_text(profile)),
                "off",  # live call: translate + suggest needs no reasoning; thinking = latency
                temperature=0.7,
                max_output_tokens=600,
            ),
        )
        it = aiter(it)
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

    buf, index, last_partial = "", 0, ""

    def emit(parsed: dict[str, Any]) -> dict[str, Any]:
        nonlocal index
        if parsed["type"] == "suggestion":
            parsed["index"] = index
            index += 1
        return parsed

    async for chunk in chunks():
        delta = chunk.text or ""
        if not delta:
            continue
        if stamps is not None and "d" not in stamps:
            stamps["d"] = now_ms()  # (d) first token received
        buf += delta
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if (p := _parse_line(line)) is not None:
                last_partial = ""
                yield emit(p)
        m = _PARTIAL.search(buf)
        if m and m.group(2) != last_partial:
            last_partial = m.group(2)
            text = _unescape(last_partial)
            if m.group(1) == "translation":
                yield {"type": "translation_partial", "vi": text}
            else:
                yield {"type": "partial", "index": index, "en": text}
    if (p := _parse_line(buf)) is not None:
        yield emit(p)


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
