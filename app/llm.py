"""Azure OpenAI: streamed reply suggestions + post-session summary."""

import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncAzureOpenAI

from .config import settings
from .profile import profile_as_text

log = logging.getLogger(__name__)

_client: AsyncAzureOpenAI | None = None


def client() -> AsyncAzureOpenAI:
    global _client
    if _client is None:
        _client = AsyncAzureOpenAI(
            azure_endpoint=settings.openai_endpoint,
            api_key=settings.openai_key,
            api_version=settings.openai_api_version,
            timeout=20,
            max_retries=1,
        )
    return _client


SUGGEST_SYSTEM = """You are a live conversation copilot for a Vietnamese speaker who is in a \
real-time spoken English conversation (in person or on a Teams call). The other person just \
finished speaking. Suggest replies the user can SAY OUT LOUD right now.

About the user:
{profile}

Rules:
- Give exactly 3 replies (2 if the turn is trivial, e.g. "thanks", "bye").
- Natural, spoken, conversational English that a fluent colleague would say. Short: usually \
1 sentence, max 2. No textbook phrasing, no stiff formality, no emoji.
- Make them meaningfully different (e.g. agree / ask a follow-up / give an update or politely \
push back). Avoid the user's overused phrases. Prefer simple grammar the user can say easily.
- If the other person asked a question, at least one reply must directly answer it (use a \
plausible placeholder like "[day]" only if you truly cannot know the fact).
- "vi" is a short, natural Vietnamese meaning of the reply (not word-for-word).
- "tone" is one of: casual, neutral, formal.

Output format: one JSON object per line (JSON Lines), nothing else, no code fences:
{{"en": "...", "vi": "...", "tone": "casual"}}"""


def _transcript_text(turns: list[dict[str, Any]]) -> str:
    who = {"them": "Them", "me": "Me (user)"}
    return "\n".join(f"{who.get(t['speaker'], t['speaker'])}: {t['text_en']}" for t in turns)


_EN_PARTIAL = re.compile(r'"en"\s*:\s*"((?:[^"\\]|\\.)*)')


def _unescape(s: str) -> str:
    try:
        return json.loads(f'"{s}"')
    except json.JSONDecodeError:
        return s.replace('\\"', '"')


async def stream_suggestions(
    profile: dict[str, Any], history: list[dict[str, Any]], last_turn: str
) -> AsyncIterator[dict[str, Any]]:
    """Yields {'type': 'partial', 'index', 'en'} while a line streams in, then
    {'type': 'suggestion', 'index', 'en', 'vi', 'tone'} once each line is complete."""
    messages = [
        {"role": "system", "content": SUGGEST_SYSTEM.format(profile=profile_as_text(profile))},
        {
            "role": "user",
            "content": (
                f"Conversation so far (most recent last):\n{_transcript_text(history)}\n\n"
                f'They just said: "{last_turn}"\n\nSuggest replies now.'
            ),
        },
    ]
    stream = await client().chat.completions.create(
        model=settings.openai_deployment,
        messages=messages,
        temperature=0.7,
        max_tokens=350,
        stream=True,
    )
    buf = ""
    index = 0
    last_partial = ""

    def parse_line(line: str) -> dict[str, Any] | None:
        line = line.strip().strip(",")
        if not line.startswith("{"):
            return None
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None
        en = str(obj.get("en", "")).strip()
        if not en:
            return None
        tone = str(obj.get("tone", "neutral")).lower()
        if tone not in ("casual", "neutral", "formal"):
            tone = "neutral"
        return {"en": en, "vi": str(obj.get("vi", "")).strip(), "tone": tone}

    async for chunk in stream:
        if not chunk.choices:  # Azure sends a prompt-filter chunk first
            continue
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        buf += delta
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if (s := parse_line(line)) is not None:
                yield {"type": "suggestion", "index": index, **s}
                index += 1
                last_partial = ""
        m = _EN_PARTIAL.search(buf)
        if m and m.group(1) != last_partial:
            last_partial = m.group(1)
            yield {"type": "partial", "index": index, "en": _unescape(last_partial)}
    if (s := parse_line(buf)) is not None:
        yield {"type": "suggestion", "index": index, **s}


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
        who = "Me" if t["speaker"] == "me" else "Them"
        lines.append(f"{who}: {t['text_en']}")
        for g in t.get("suggestions", []):
            lines.append(f"    [suggested reply ({g['tone']})]: {g['en']}")
    resp = await client().chat.completions.create(
        model=settings.openai_deployment,
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM.format(profile=profile_as_text(profile))},
            {"role": "user", "content": "Transcript:\n" + "\n".join(lines)},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content or "{}")
