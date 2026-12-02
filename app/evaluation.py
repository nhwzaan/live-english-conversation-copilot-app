"""Post-session rubric evaluation: Fluency (text proxy), Vocabulary, Grammar from the user's
own turns, and optional Pronunciation from short audio clips of those turns.

Scores are produced by Gemini against evaluation/rubric.md. Evidence quotes are checked in
code: a quote that isn't verbatim from the user's turns is dropped, never shown as evidence.
"""

import asyncio
import json
import logging
import re
from difflib import SequenceMatcher
from typing import Any

from google.genai import types

from . import llm
from .config import ROOT, settings

log = logging.getLogger(__name__)

RUBRIC_PATH = ROOT / "evaluation" / "rubric.md"
TEXT_CRITERIA = ("fluency", "vocabulary", "grammar")
MAX_CLIPS = 10
MAX_CLIP_BYTES = 16000 * 2 * 20 + 44  # 20 s of 16 kHz mono 16-bit WAV
MAX_TOTAL_AUDIO_BYTES = 4_000_000


# --------------------------------------------------------------------------- rubric


def load_rubric() -> dict[str, Any]:
    """Splits rubric.md into the summary block and one section per criterion, and reports
    which level descriptors are still unfilled placeholders."""
    text = RUBRIC_PATH.read_text(encoding="utf-8") if RUBRIC_PATH.exists() else ""
    sections: dict[str, str] = {}
    for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S):
        sections[m.group(1).strip().lower()] = m.group(2).strip()
    summary = next((v for k, v in sections.items() if k.startswith("key level-4")), "")
    unfilled = {
        c: len(re.findall(r"<!--\s*PASTE", sections.get(c, "")))
        for c in (*TEXT_CRITERIA, "pronunciation")
    }
    return {"summary": summary, "sections": sections, "unfilled": unfilled}


def _rubric_block(rubric: dict[str, Any], criteria: tuple[str, ...]) -> str:
    parts = [f"Key level-4 markers:\n{rubric['summary']}"]
    for c in criteria:
        body = re.sub(r"<!--.*?-->", "", rubric["sections"].get(c, ""), flags=re.S).strip()
        filled = re.sub(r"### Level \d\s*", "", body).strip()
        parts.append(
            f"## {c.title()}\n{body}"
            if filled
            else f"## {c.title()}\n(level descriptors not provided: use the key markers above "
            f"and standard IELTS band descriptors for {c})"
        )
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- fluency proxy

_FILLERS = [
    "um", "uh", "erm", "hmm", "like", "you know", "i mean", "sort of", "kind of", "actually",
    "basically", "how to say", "yeah yeah", "okay okay",
]  # fmt: skip
_SELF_CORRECTION = [
    r"\bi mean\b", r"\bsorry\b", r"\bno,? wait\b", r"\bhow to say\b", r"\bwhat do you call\b",
    r"\blet me rephrase\b", r"\bor rather\b", r"\bi meant\b",
]  # fmt: skip
_CONNECTIVES = [
    "and", "but", "so", "because", "although", "though", "even though", "however", "actually",
    "anyway", "which", "that said", "on the other hand", "as long as", "since", "while",
    "whereas", "unless", "otherwise", "besides", "in fact", "the thing is", "to be honest",
    "honestly", "on top of that", "which is why", "as a result", "for example", "for instance",
    "in other words", "what i mean is", "then", "after that", "if", "when", "whereas",
]  # fmt: skip
_BASIC = {"and", "but", "so", "because", "then", "if", "when"}


def _count_phrase(text: str, phrase: str) -> int:
    return len(re.findall(rf"\b{re.escape(phrase)}\b", text))


def fluency_proxy(my_turns: list[str]) -> dict[str, Any]:
    """Text-only signals for fluency. A proxy: speech rate, pauses and hesitations are not
    in a transcript, and Web Speech drops most "um/uh" before we ever see the text."""
    joined = " ".join(t.lower() for t in my_turns)
    words = re.findall(r"[a-z']+", joined)
    n = max(1, len(words))
    lengths = [len(re.findall(r"[a-z']+", t.lower())) for t in my_turns]
    fillers = {f: c for f in _FILLERS if (c := _count_phrase(joined, f))}
    repeats = sum(1 for a, b in zip(words, words[1:], strict=False) if a == b and len(a) > 1)
    corrections = sum(len(re.findall(p, joined)) for p in _SELF_CORRECTION)
    connectives = {c: k for c in _CONNECTIVES if (k := _count_phrase(joined, c))}
    total_conn = sum(connectives.values()) or 1
    basic_share = sum(v for c, v in connectives.items() if c in _BASIC) / total_conn
    return {
        "my_turns": len(my_turns),
        "words": len(words),
        "avg_words_per_turn": round(len(words) / max(1, len(my_turns)), 1),
        "longest_turn_words": max(lengths, default=0),
        "fillers": fillers,
        "fillers_per_100_words": round(100 * sum(fillers.values()) / n, 1),
        "immediate_word_repeats": repeats,
        "self_corrections": corrections,
        "connectives_used": connectives,
        "distinct_connectives": len(connectives),
        "share_and_but_so_because": round(basic_share, 2),
        "caveat": (
            "Text proxy only: no speech rate, pauses or hesitation timing. Web Speech removes "
            "most um/uh, so filler counts are a lower bound."
        ),
    }


# --------------------------------------------------------------------------- text evaluation

TEXT_SYSTEM = """You are a strict, fair speaking examiner. Score the candidate's spoken \
English against the rubric below. You only see an automatic transcript (no audio), so \
FLUENCY must be judged from text proxies only (fillers, repetition, self-correction, \
connective variety, turn length and coherence) and you must say so.

{rubric}

Candidate background (for context only, do not score it): {background}

Rules:
- Score ONLY the lines marked ME. Lines marked THEM are context.
- Scores are integers 1-5 per the rubric. Do not inflate: level 4 requires the level-4 \
markers to be clearly present across several turns.
- Evidence: 2-3 quotes per criterion, copied EXACTLY character-for-character from ME lines \
(a short span of a line is fine). Never paraphrase or fix a quote.
- gap_to_target: what specifically separates this performance from level 4 (or 5, if it is \
already 4), naming rubric features.
- next_steps: 2-3 concrete, practicable actions for the next session (e.g. "use 'which \
is why' / 'even though' at least twice", "practise 'I've + past participle' for recent \
results: 'I've fixed it' not 'I have fixed it yesterday'").
- This is SPEAKING: all advice must be about natural spoken English. Suggest spoken \
discourse markers ("actually", "the thing is", "that said", "which is why", "on top of \
that", "even though", "to be honest"), never written/essay connectors ("furthermore", \
"moreover", "consequently", "nevertheless", "in conclusion").
- Write feedback in English; add a one-sentence Vietnamese summary in summary_vi.

Return JSON only:
{{"fluency": {{"score": 1-5, "evidence": ["..."], "gap_to_target": "...", \
"next_steps": ["..."]}},
 "vocabulary": {{same keys}},
 "grammar": {{same keys}},
 "summary_vi": "..."}}"""


def _norm_quote(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip(" .,\"'").lower()


def verify_quotes(result: dict[str, Any], my_turns: list[str]) -> None:
    """Keep only evidence that literally appears in the user's turns (ignoring case,
    whitespace and surrounding punctuation)."""
    haystack = [_norm_quote(t) for t in my_turns]
    for c in TEXT_CRITERIA:
        block = result.get(c) or {}
        kept, dropped = [], []
        for q in block.get("evidence") or []:
            nq = _norm_quote(str(q))
            (kept if nq and any(nq in h for h in haystack) else dropped).append(str(q))
        block["evidence"], block["dropped_quotes"] = kept, dropped
        result[c] = block


def _clamp_score(v: Any) -> int | None:
    try:
        return max(1, min(5, round(float(v))))
    except (TypeError, ValueError):
        return None


async def evaluate_text(
    session: dict[str, Any], profile: dict[str, Any], rubric: dict[str, Any]
) -> dict[str, Any]:
    lines, mine = [], []
    for t in session["turns"]:
        text = t["text_en"].strip()
        if not text or t["speaker"] == "echo":
            continue  # echo = the other side picked up by the mic, not the user speaking
        if t["speaker"] == "me":
            mine.append(text)
            lines.append(f"ME: {text}")
        else:
            lines.append(f"THEM: {text}")
    if not mine:
        raise ValueError("No turns marked 'Me' in this session; nothing to evaluate.")
    proxy = fluency_proxy(mine)
    background = profile.get("english_level") or "not given"
    prompt = (
        "Fluency text-proxy metrics computed from the ME lines:\n"
        f"{json.dumps(proxy, ensure_ascii=False)}\n\nTranscript:\n" + "\n".join(lines)
    )
    resp = await llm._with_retries(
        lambda: llm.client().aio.models.generate_content(
            model=settings.eval_model,
            contents=prompt,
            config=llm._config(
                TEXT_SYSTEM.format(
                    rubric=_rubric_block(rubric, TEXT_CRITERIA), background=background
                ),
                settings.gemini_thinking_level,
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
    )
    result = json.loads(resp.text or "{}")
    for c in TEXT_CRITERIA:
        block = result.get(c) or {}
        block["score"] = _clamp_score(block.get("score"))
        result[c] = block
    verify_quotes(result, mine)
    result["fluency"]["proxy"] = proxy
    result["fluency"]["note"] = (
        "Fluency is estimated from the transcript only (fillers, repetition, self-correction, "
        "connective variety). It cannot hear pace or pauses."
    )
    return result


# --------------------------------------------------------------------------- pronunciation

PRON_SYSTEM = """You are a pronunciation examiner. You get short audio clips of ONE \
speaker (a Vietnamese speaker of English). You are NOT told what was said: listen.

{rubric}

Steps:
1. For each clip, write exactly what you hear in "heard". If a clip has no intelligible \
human speech (silence, music, tones, noise), write "" for it. Do not guess or invent words.
2. Score pronunciation 1-5 against the rubric, judging intelligibility and the rubric \
features (individual sounds, word stress, sentence stress/intonation, connected speech).
3. Name specific words and sounds from the clips that reduced clarity. Typical \
Vietnamese-L1 issues to listen for (report only what you actually hear): dropped final \
consonants (/t/, /d/, /k/, /s/, /z/), consonant clusters, /θ/ /ð/, /ʃ/ vs /s/, vowel length \
(ship/sheep), word stress, flat or choppy intonation.
4. If no clip has intelligible speech, give score null.

Return JSON only:
{{"clips": [{{"clip": <number>, "heard": "..."}}], "score": 1-5 or null, \
"issues": [{{"word_or_sound": "...", "clip": <number>, "note": "what was unclear and how \
to fix it"}}], "gap_to_target": "...", "next_steps": ["..."], "confidence_note": "..."}}"""

MATCH_THRESHOLD = 0.6


def _wav_ok(b: bytes) -> bool:
    return len(b) > 44 and b[:4] == b"RIFF" and b[8:12] == b"WAVE"


def _similarity(a: str, b: str) -> float:
    wa, wb = re.findall(r"[a-z0-9']+", a.lower()), re.findall(r"[a-z0-9']+", b.lower())
    if not wa or not wb:
        return 0.0
    return SequenceMatcher(None, wa, wb, autojunk=False).ratio()


async def evaluate_pronunciation(
    clips: list[dict[str, Any]], rubric: dict[str, Any]
) -> dict[str, Any]:
    """clips: [{'text': what Web Speech recognized, 'wav': bytes}]. Audio stays in memory: it
    arrives in the request body and is sent inline to Gemini; nothing is written to disk.

    Guard against audio hallucination (measured: given the recognizer text, the model scored
    a clip of pure tones 4/5 and invented word-level issues). So the model is NOT given the
    recognizer text; it transcribes the audio itself, and the score is only kept if its
    transcripts match what Web Speech heard for at least half of the clips."""
    usable, total = [], 0
    for c in clips:
        b = c.get("wav") or b""
        if not _wav_ok(b) or len(b) > MAX_CLIP_BYTES or total + len(b) > MAX_TOTAL_AUDIO_BYTES:
            continue
        usable.append(c)
        total += len(b)
        if len(usable) >= MAX_CLIPS:
            break
    if not usable:
        raise ValueError("No usable audio clips (need WAV, up to 10 clips of <= 20 s).")
    parts: list[Any] = []
    for i, c in enumerate(usable, 1):
        parts.append(f"Clip {i}:")
        parts.append(types.Part.from_bytes(data=c["wav"], mime_type="audio/wav"))
    parts.append("Transcribe each clip, then score the speaker's pronunciation.")
    resp = await llm._with_retries(
        lambda: llm.client().aio.models.generate_content(
            model=settings.eval_model,
            contents=parts,
            config=llm._config(
                PRON_SYSTEM.format(rubric=_rubric_block(rubric, ("pronunciation",))),
                settings.gemini_thinking_level,
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
    )
    result = json.loads(resp.text or "{}")
    heard = {int(c.get("clip", 0)): str(c.get("heard", "")) for c in result.get("clips") or []}
    check = []
    for i, c in enumerate(usable, 1):
        sim = _similarity(c.get("text", ""), heard.get(i, ""))
        check.append(
            {
                "clip": i,
                "web_speech_heard": c.get("text", ""),
                "gemini_heard": heard.get(i, ""),
                "match": round(sim, 2),
                "verified": sim >= MATCH_THRESHOLD,
            }
        )
    verified = sum(1 for x in check if x["verified"])
    result["transcript_check"] = check
    result["score"] = _clamp_score(result.get("score"))
    if verified < max(1, (len(check) + 1) // 2):
        result["withheld_reason"] = (
            f"Only {verified}/{len(check)} clips were verified (the audio model's transcript "
            "did not match what Web Speech heard), so the score is not reliable and was "
            "withheld. Check the mic level or record longer turns."
        )
        result["model_score_unverified"] = result["score"]
        result["score"] = None
    result.pop("clips", None)
    result["clips_used"] = len(usable)
    result["audio_seconds"] = round(sum((len(c["wav"]) - 44) / 32000 for c in usable), 1)
    return result


# --------------------------------------------------------------------------- entry point


async def evaluate_session(
    session: dict[str, Any], profile: dict[str, Any], clips: list[dict[str, Any]] | None
) -> dict[str, Any]:
    rubric = load_rubric()
    jobs: list[Any] = [evaluate_text(session, profile, rubric)]
    if clips:
        jobs.append(evaluate_pronunciation(clips, rubric))
    results = await asyncio.gather(*jobs, return_exceptions=True)
    if isinstance(results[0], BaseException):
        raise results[0]
    out: dict[str, Any] = results[0]
    if clips:
        pron = results[1]
        if isinstance(pron, BaseException):
            log.warning("Pronunciation evaluation failed: %s", pron)
            out["pronunciation"] = {"score": None, "error": str(pron)}
        else:
            out["pronunciation"] = pron
    out["rubric_unfilled"] = {k: v for k, v in rubric["unfilled"].items() if v}
    out["model"] = settings.eval_model
    return out
