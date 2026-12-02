"""LLM layer: one streamed call per utterance (translation + reply suggestions), and summaries.

The live call answers in a plain line format so each line can be rendered the moment it
completes:
    K: quick|open
    T: <Vietnamese translation of what they said>
    S1: <reply> | <Vietnamese meaning> | <casual|neutral|formal>
    S2: <reply> | ...   or, for open questions,   L: <part> // <part> // ... | <gist> | <tone>

Gemini is the primary provider. If GROQ_API_KEY is set, the same prompt is hedged to Groq
(OpenAI-compatible) when Gemini is slow or failing; whichever yields a valid line first wins.
"""

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from openai import AsyncOpenAI

from .config import settings
from .profile import profile_as_text

log = logging.getLogger(__name__)

MAX_SUGGESTIONS = 2
LIVE_MAX_OUTPUT_TOKENS = 480  # K + T + S1 + a full L answer (or S2), with Vietnamese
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


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
_groq: AsyncOpenAI | None = None


def groq_client() -> AsyncOpenAI:
    global _groq
    if _groq is None:
        _groq = AsyncOpenAI(
            base_url=GROQ_BASE_URL,
            api_key=settings.groq_key,
            max_retries=0,  # the hedge itself is the retry strategy
            timeout=20.0,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(20.0, connect=5.0),
                limits=httpx.Limits(keepalive_expiry=120.0, max_keepalive_connections=4),
            ),
        )
    return _groq


async def warm_up() -> None:
    """Open (or refresh) the TLS connections before the first utterance. These are metadata
    calls, not generation requests."""

    async def one(name: str, call: Callable[[], Awaitable[Any]]) -> None:
        try:
            t0 = time.perf_counter()
            await call()
            log.info("%s connection warm (%.0f ms)", name, (time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001 - warm-up is best effort
            log.warning("%s warm-up failed: %s", name, e)

    jobs = [one("Gemini", lambda: client().aio.models.get(model=settings.gemini_model))]
    if settings.groq_configured:
        jobs.append(one("Groq", lambda: groq_client().models.list()))
    await asyncio.gather(*jobs)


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

STEP 1 - judge what they just said:
- quick: status check, yes/no question, logistics, instruction, thanks/greeting, anything \
with a short obvious answer.
- open: an open-ended or opinion question, or an invitation to share something personal \
("where have you traveled?", "what do you think about X?", "how's life in Vietnam?", \
"what did you get up to this weekend?").

STEP 2 - output exactly 4 lines, nothing else (no markdown, no blank lines, no quotes).
If K is quick:
K: quick
T: <Vietnamese translation of what they said>
S1: <short English reply> | <short Vietnamese meaning> | <casual|neutral|formal>
S2: <a different short reply> | <short Vietnamese meaning> | <casual|neutral|formal>
If K is open:
K: open
T: <Vietnamese translation of what they said>
S1: <short English reply> | <short Vietnamese meaning> | <casual|neutral|formal>
L: <direct answer> // <concrete detail or short story> // <opinion or feeling> // \
<optional question back> | <one-line Vietnamese gist> | <casual|neutral|formal>
S1 is REQUIRED in both cases and always comes before S2/L: it is what the user can say \
immediately while the full answer is still loading.

Rules for S1/S2:
- Natural, spoken, conversational English a fluent colleague would say. One sentence, \
rarely two. No textbook phrasing, no stiff formality, no emoji.
- S1 and S2 must differ meaningfully (e.g. answer/agree vs. follow-up question or polite \
push-back). Avoid the user's overused phrases. Prefer grammar the user can say easily.
- If they asked a question, S1 answers it directly (use a placeholder like "[day]" only if \
you truly cannot know the fact).

Level-4 speaking (the user is working toward band 4-5 on fluency, vocabulary and grammar). \
Apply these lightly; natural spoken English always wins:
- Vary connectives and discourse markers instead of defaulting to "and / but / so": e.g. \
"actually", "to be honest", "that said", "the thing is", "on top of that", "which is why", \
"as long as", "even though", "anyway". Don't reuse the same one across S1, S2 and L.
- Where it fits naturally, use one more complex structure (a relative clause, a \
conditional, "the reason ... is that ...", "what I'd suggest is ...", "if we'd ...") but \
keep sentences short enough to say in one breath.
- Prefer one precise or slightly less common word or natural idiom over a vague one \
("pretty swamped" over "very busy", "a quick sanity check" over "check"), never obscure.
- If the user's own last turn ("Me") was broken or hard to follow, S2 may be a cleaner \
paraphrase of what they were trying to say, starting naturally ("What I mean is ...", \
"In other words ..."), instead of a second reply.
- Still spoken style: no essay language ("Furthermore", "Moreover", "In conclusion").

Rules for L (the full answer to an open question):
- Answer the way native speakers do in conversation: direct answer first, then a concrete \
detail or short story, then an opinion or feeling, optionally ending by bouncing a question \
back. 3-6 short spoken sentences in total, "//" between the parts. Not an essay, no lists.
- FACTS ABOUT THE USER'S LIFE (places, trips, food, hobbies, family, pets, habits, likes, \
feelings, opinions) may come ONLY from the profile above. Never invent them, not even \
plausible-sounding ones: no "I love X", "I usually", "the food was amazing", "I spent time \
in" unless the profile says so.
- For opinion questions, build on the matching "take" in the profile. With no matching \
take, do not pick a side for the user: keep it neutral (e.g. "I've been thinking about \
that a lot") and put "[fill in your own detail]" where their view goes.
- Whenever the profile lacks a needed fact, put "[fill in your own detail]" where that fact \
goes and keep the surrounding words generic.
- HARD CHECK before writing L: the detail/story part and the opinion/feeling part must EACH \
either restate something that is literally in the profile, or contain \
"[fill in your own detail]". If neither, rewrite that part.
- Example with no relevant profile facts: "Hmm, a few places actually. // The one I \
remember most is [fill in your own detail], mainly because of [fill in your own detail]. // \
For me it was [fill in your own detail]. // What about you, been anywhere good lately?"
- The same rule applies to S1: never state an invented personal fact there either."""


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


_K_LINE = re.compile(r"^\W*K\W*:\s*(\w+)", re.I)
_T_LINE = re.compile(r"^\W*T\W*:\s*(.+)$", re.I)
_S_LINE = re.compile(r"^\W*(S\s*\d|L)\W*:\s*(.+)$", re.I)
_TONES = ("casual", "neutral", "formal")


_QUOTES = " \"'“”‘’`"


def _unquote(s: str) -> str:
    """Some models (e.g. gpt-oss on Groq) wrap fields, or the whole line, in quotes."""
    return s.strip().strip(_QUOTES).strip()


def parse_line(line: str) -> dict[str, Any] | None:
    line = line.strip().replace("**", "")
    if not line:
        return None
    if m := _K_LINE.match(line):
        return {"type": "kind", "kind": "open" if m.group(1).lower() == "open" else "quick"}
    if m := _T_LINE.match(line):
        return {"type": "translation", "vi": _unquote(m.group(1))}
    if m := _S_LINE.match(line):
        long = m.group(1).upper() == "L"
        parts = [_unquote(p) for p in m.group(2).split("|")]
        en = parts[0]
        if long:  # full answer: one sentence group per line, so it's skimmable while speaking
            en = "\n".join(_unquote(p) for p in en.split("//") if _unquote(p))
        if not en:
            return None
        vi = parts[1] if len(parts) > 1 else ""
        tone = parts[2].lower().strip(" .") if len(parts) > 2 else "neutral"
        tone = tone if tone in _TONES else "neutral"
        return {"type": "suggestion", "en": en, "vi": vi, "tone": tone, "long": long}
    return None


async def _gemini_deltas(
    ctx: LiveContext,
    prompt: str,
    on_wait: Callable[[float], Awaitable[None]] | None,
    attempts: int,
) -> AsyncIterator[str]:
    """Gemini text deltas. attempts=1 (hedged mode): a 429/503 raises right away so the hedge
    can take over instead of sleeping through a backoff."""

    async def open_stream() -> tuple[AsyncIterator[Any], Any]:
        # Errors (e.g. 429) can surface on the first chunk, so pull it inside the retry.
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

    stream, first = await _with_retries(open_stream, on_wait, attempts=attempts)
    try:
        if first is not None and first.text:
            yield first.text
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
    finally:
        with contextlib.suppress(Exception):
            await stream.aclose()


async def _groq_deltas(ctx: LiveContext, prompt: str) -> AsyncIterator[str]:
    """Same system prompt and line format on Groq's OpenAI-compatible endpoint."""
    kwargs: dict[str, Any] = {
        "model": settings.groq_model,
        "messages": [
            {"role": "system", "content": ctx.system},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.7,
        "max_tokens": LIVE_MAX_OUTPUT_TOKENS,
    }
    if settings.groq_model.startswith("openai/gpt-oss"):
        # Reasoning model: reasoning tokens arrive in a separate field (ignored here) but
        # still cost time and count toward max_tokens, so keep effort low and add headroom.
        kwargs["reasoning_effort"] = "low"
        kwargs["max_tokens"] = LIVE_MAX_OUTPUT_TOKENS + 400
    stream = await groq_client().chat.completions.create(**kwargs)
    async with stream:
        async for chunk in stream:
            if chunk.choices and (text := chunk.choices[0].delta.content):
                yield text


FIRST_CHUNK_TIMEOUT_S = 15.0  # free-tier first tokens can legitimately take 5-7 s
STALL_TIMEOUT_S = 6.0  # silence mid-stream = treat the provider as failed, don't hang


class ProviderStalled(Exception):
    pass


async def _lines(deltas: AsyncIterator[str], name: str, st: dict[str, Any]):
    """Provider-agnostic: split a text stream into lines and yield each parsed line.
    A provider that goes silent raises ProviderStalled instead of hanging the turn."""
    buf = ""
    it = aiter(deltas)
    while True:
        timeout = STALL_TIMEOUT_S if f"d_{name}" in st else FIRST_CHUNK_TIMEOUT_S
        try:
            delta = await asyncio.wait_for(anext(it), timeout)
        except StopAsyncIteration:
            break
        except TimeoutError as e:
            raise ProviderStalled(f"{name}: no output for {timeout:.0f}s") from e
        st.setdefault(f"d_{name}", now_ms())  # first token from this provider
        buf += delta
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if p := parse_line(line):
                yield p
    if p := parse_line(buf):
        yield p


_END = object()


async def _race(ctx: LiveContext, prompt: str, st: dict[str, Any]):
    """Hedged request. Gemini starts at once; Groq starts when Gemini has produced no
    suggestion line HEDGE_MS after the request (st["c"]), or immediately if Gemini errors
    (429/503/stall). The first provider to yield a suggestion line (S1/S2/L) wins and the
    other is cancelled; the first translation line from either provider is forwarded at once.
    Yields (provider, parsed_line)."""
    q: asyncio.Queue = asyncio.Queue()
    tasks: dict[str, asyncio.Task] = {}

    def start(name: str, gen: AsyncIterator[dict[str, Any]]) -> None:
        async def pump() -> None:
            try:
                async for item in gen:
                    await q.put((name, item))
                await q.put((name, _END))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - reported through the queue
                await q.put((name, e))

        tasks[name] = asyncio.create_task(pump())

    def hedge(reason: str) -> None:
        if "groq" in tasks:
            return
        st["hedge"], st["h"] = reason, now_ms()
        log.info("Hedge fired (%s) %.0f ms after request", reason, st["h"] - st["c"])
        start("groq", _lines(_groq_deltas(ctx, prompt), "groq", st))

    start("gemini", _lines(_gemini_deltas(ctx, prompt, None, attempts=1), "gemini", st))
    deadline = time.monotonic() + settings.hedge_ms / 1000
    winner: str | None = None
    failed: dict[str, BaseException] = {}
    held_kind: dict[str, dict[str, Any]] = {}
    translation_sent = False
    try:
        while True:
            timeout = None
            if winner is None and "groq" not in tasks:
                timeout = max(0.0, deadline - time.monotonic())
            try:
                name, item = await asyncio.wait_for(q.get(), timeout)
            except TimeoutError:
                hedge("timer")
                continue
            if winner is not None and name != winner:
                continue  # late output from the cancelled loser
            if item is _END or isinstance(item, BaseException):
                if name == winner:
                    if isinstance(item, BaseException):
                        raise item
                    return
                failed[name] = (
                    item if isinstance(item, BaseException) else RuntimeError(f"{name}: no output")
                )
                log.warning("%s failed before its first line: %s", name, failed[name])
                if name == "gemini" and "groq" not in tasks:
                    hedge("error")
                elif all(n in failed for n in tasks):
                    raise failed.get("gemini") or failed[name]
                continue
            if winner is None:
                # Only a suggestion line decides the race. Measured on real calls: Gemini can
                # send K (2 tokens) or even T and then stall for seconds before S1, so
                # winning on those would leave the user with nothing to say. The first T
                # from either provider is still shown at once; K is held for the winner.
                if item["type"] == "kind":
                    held_kind[name] = item
                    continue
                if item["type"] == "translation":
                    if not translation_sent:
                        translation_sent = True
                        st["tr_prov"] = name
                        yield name, item
                    continue
                winner = name
                st["prov"], st["d"] = name, st.get(f"d_{name}")
                for other, task in tasks.items():
                    if other != name:
                        task.cancel()
                if name in held_kind:
                    yield name, held_kind[name]
            elif item["type"] == "translation" and translation_sent:
                continue  # already shown from whichever provider translated first
            yield name, item
    finally:
        for task in tasks.values():
            task.cancel()


async def stream_reply_help(
    ctx: LiveContext,
    history: list[dict[str, Any]],
    utterance: str,
    on_wait: Callable[[float], Awaitable[None]] | None = None,
    stamps: dict[str, Any] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yields, each as soon as its line is complete: {'type': 'kind', 'kind'} (quick|open),
    {'type': 'translation', 'vi'}, then 2 x {'type': 'suggestion', 'index', 'en', 'vi', 'tone',
    'long'} (S1 short first; then S2 short, or the full answer L for open questions).
    Every item carries 'provider'. Stamps: c (request sent; the hedge timer starts here),
    d (first token of the winning provider), prov, and hedge/h if the hedge fired."""
    prompt = (
        f"Conversation so far (most recent last):\n"
        f"{_transcript_text(history[-HISTORY_TURNS:]) or '(start)'}\n\n"
        f'They just said: "{utterance}"'
    )
    st: dict[str, Any] = stamps if stamps is not None else {}
    st["c"] = now_ms()  # (c) LLM request sent
    index = 0

    if settings.groq_configured:
        source = _race(ctx, prompt, st)
    else:  # Gemini only, with the usual short 429/5xx backoff

        async def gemini_only():
            st["prov"] = "gemini"
            async for item in _lines(_gemini_deltas(ctx, prompt, on_wait, 3), "gemini", st):
                st.setdefault("d", st.get("d_gemini"))
                yield "gemini", item

        source = gemini_only()

    async with contextlib.aclosing(source) as lines:
        async for provider, p in lines:
            if p["type"] == "suggestion":
                if index >= MAX_SUGGESTIONS:
                    break
                p["index"] = index
                index += 1
            p["provider"] = provider
            yield p
            if index >= MAX_SUGGESTIONS:
                break  # all we need; closing the source cancels the provider stream


# --------------------------------------------------------------------------- system audio

TRANSCRIBE_SYSTEM = """You transcribe ONE short audio segment from the other person in a \
live English work call (e.g. Teams). Output EXACTLY these two lines and nothing else:
E: <exact English transcript of what is said>
T: <natural Vietnamese translation of it>

Rules:
- Transcribe only words actually spoken in this segment. Never guess, complete or invent \
words; if the segment starts or ends mid-word, leave that word out.
- Ignore music, notification sounds, keyboard and background noise. If there is no \
intelligible human speech, output "E:" and "T:" with nothing after them.
- Drop pure fillers (um, uh); keep everything else as said, including false starts.
- Use normal punctuation and capitalization."""

_E_LINE = re.compile(r"^\W*E\W*:\s*(.*)$", re.I)
_TX_CONFIG: types.GenerateContentConfig | None = None


def _tx_config() -> types.GenerateContentConfig:
    global _TX_CONFIG
    if _TX_CONFIG is None or _TX_CONFIG.thinking_config != _thinking_config("off"):
        _TX_CONFIG = _config(TRANSCRIBE_SYSTEM, "off", temperature=0.0, max_output_tokens=400)
    return _TX_CONFIG


async def transcribe_segment(wav: bytes, st: dict[str, Any]) -> tuple[str, str]:
    """Transcribe one system-audio segment (16 kHz mono WAV).

    Primary: Groq Whisper (fast, made for chunked audio); it only transcribes, so vi is ""
    and the Vietnamese comes from the suggestion call's T line. Fallback: the Gemini E/T call
    when Groq errors or GROQ_API_KEY is unset. A Whisper "no speech" verdict is final (not
    re-asked to Gemini). Sets st["tx"] to the transcriber that served the segment.
    Returns (english, vietnamese); ("", "") when there is no speech."""
    if settings.groq_configured:
        try:
            en = await _transcribe_whisper(wav, st)
            st["tx"] = "groq-whisper"
            return en, ""
        except Exception as e:  # noqa: BLE001 - any Groq failure -> Gemini
            reason = type(e).__name__
            if code := getattr(e, "status_code", None):
                reason += f" {code}"
            log.warning("Whisper failed (%s), falling back to Gemini: %s", reason, str(e)[:200])
            st["tx"] = f"gemini(fallback: {reason})"
            for k in ("tx_req", "tx_d", "tx_en", "tx_vi"):
                st.pop(k, None)
    else:
        st["tx"] = "gemini(no GROQ_API_KEY)"
    return await _transcribe_gemini(wav, st)


# Whisper hallucinates on silence, music and noise; these are its well-known inventions.
_WHISPER_PHANTOMS = {
    "thank you", "thank you so much", "thanks for watching", "thank you for watching",
    "thanks for watching and see you next time", "please subscribe", "subscribe",
    "you", "bye", "bye bye", "okay", "so", "the end", "music",
    "subtitles by the amara org community", "transcription by castingwords",
}  # fmt: skip
NO_SPEECH_PROB_MAX = 0.6  # Whisper's own no-speech threshold...
AVG_LOGPROB_MIN = -1.0  # ...applied together with low confidence, as in openai/whisper
COMPRESSION_RATIO_MAX = 2.4  # higher = repetitive loop ("you you you ...")
FALLBACK_TEMPERATURE_MIN = 0.2  # Whisper re-decoded at higher temperature = unreliable


def _whisper_keep(seg: dict[str, Any], text: str) -> tuple[bool, str]:
    """Garbage/no-speech guard for one Whisper segment. Returns (keep, reason)."""
    nsp = float(seg.get("no_speech_prob") or 0)
    lp = float(seg.get("avg_logprob") or 0)
    cr = float(seg.get("compression_ratio") or 0)
    temp = float(seg.get("temperature") or 0)
    if temp >= FALLBACK_TEMPERATURE_MIN:
        # Measured on Groq: every transcript Whisper invented for non-speech audio ("WOOOOO",
        # "I'll see you next time.") came from its temperature fallback, i.e. the greedy
        # decode at 0.0 failed Whisper's own quality checks. Clean speech decodes at 0.0.
        return False, f"temperature fallback {temp:.1f} (low-confidence decode)"
    if nsp > NO_SPEECH_PROB_MAX and lp < AVG_LOGPROB_MIN:
        return False, f"no_speech_prob {nsp:.2f} & avg_logprob {lp:.2f}"
    if cr > COMPRESSION_RATIO_MAX:
        return False, f"compression_ratio {cr:.2f} (repetition)"
    norm = re.sub(r"[^a-z ]", "", text.lower()).strip()
    # Groq returns no_speech_prob 0.0 even for pure noise (measured), so confidence alone
    # decides: a clearly spoken "Thank you." has avg_logprob well above -0.5.
    if norm in _WHISPER_PHANTOMS and (nsp > 0.2 or lp < -0.5):
        return False, f"phantom phrase {text.strip()!r} (no_speech_prob {nsp:.2f})"
    if not re.search(r"[A-Za-z]", text):
        return False, "no letters"
    return True, ""


async def _transcribe_whisper(wav: bytes, st: dict[str, Any]) -> str:
    st["tx_req"] = now_ms()
    resp = await groq_client().audio.transcriptions.create(
        file=("segment.wav", wav, "audio/wav"),
        model=settings.groq_whisper_model,
        language="en",
        temperature=0.0,
        response_format="verbose_json",
    )
    st["tx_d"] = st["tx_en"] = now_ms()  # not streamed: first token = done
    data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    segments = data.get("segments") or []
    kept, dropped = [], []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        ok, why = _whisper_keep(seg, text)
        (kept if ok else dropped).append(text if ok else f"{text!r}: {why}")
    if not segments and data.get("text"):  # no segment detail returned: only basic checks
        text = str(data["text"]).strip()
        ok, why = _whisper_keep({}, text)
        (kept if ok else dropped).append(text if ok else f"{text!r}: {why}")
    if dropped:
        st["tx_dropped"] = dropped
    return " ".join(kept).strip()


async def _transcribe_gemini(wav: bytes, st: dict[str, Any]) -> tuple[str, str]:
    """Transcribe + translate with Gemini (E:/T: lines). Stamps: tx_req (request sent),
    tx_d (first token), tx_en / tx_vi (each line parsed)."""
    st["tx_req"] = now_ms()
    contents = [
        types.Part.from_bytes(data=wav, mime_type="audio/wav"),
        "Transcribe and translate this segment.",
    ]

    async def open_stream() -> tuple[AsyncIterator[Any], Any]:
        it = aiter(
            await client().aio.models.generate_content_stream(
                model=settings.gemini_model, contents=contents, config=_tx_config()
            )
        )
        try:
            first = await anext(it)
        except StopAsyncIteration:
            first = None
        return it, first

    stream, first = await _with_retries(open_stream, None, attempts=2)
    text = ""
    if first is not None and first.text:
        st.setdefault("tx_d", now_ms())
        text += first.text
    async for chunk in stream:
        if chunk.text:
            st.setdefault("tx_d", now_ms())
            text += chunk.text
            if "tx_en" not in st and "\n" in text:
                st["tx_en"] = now_ms()
    en = vi = ""
    for line in text.splitlines():
        if m := _E_LINE.match(line.strip()):
            en = _unquote(m.group(1))
        elif (p := parse_line(line)) and p["type"] == "translation":
            vi = p["vi"]
    st.setdefault("tx_en", now_ms())
    st["tx_vi"] = now_ms()
    return en, vi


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
        if not t["text_en"].strip() or t["speaker"] == "echo":
            continue  # echo = the other side picked up by the mic (system-audio mode)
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
