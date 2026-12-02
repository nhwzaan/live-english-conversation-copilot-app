"""Settings loaded from .env (python-dotenv)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "") or "gemini-3.8-flash"
    # Thinking level for the post-session summary only; the live call always runs with
    # thinking off/minimal (see llm.stream_reply_help).
    gemini_thinking_level: str = os.getenv("GEMINI_THINKING_LEVEL", "low")
    turn_gap_ms: int = _int("TURN_GAP_MS", 1500)
    # Fire the LLM speculatively once the interim transcript is stable this long (0 = off).
    speculative_ms: int = _int("SPECULATIVE_MS", 300)
    # COPILOT_DB lets tests/benchmarks use a throwaway database instead of your history.
    db_path: Path = Path(os.getenv("COPILOT_DB") or ROOT / "data" / "sessions.db")
    profile_path: Path = ROOT / "profile.json"
    profile_example_path: Path = ROOT / "profile.example.json"
    static_dir: Path = ROOT / "static"

    # Optional hedged fallback (Groq, OpenAI-compatible). Unset key = Gemini only.
    groq_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "") or "openai/gpt-oss-20b"
    # System-audio transcription (primary when GROQ_API_KEY is set; Gemini is the fallback).
    groq_whisper_model: str = os.getenv("GROQ_WHISPER_MODEL", "") or "whisper-large-v3-turbo"
    # Fire Groq too if Gemini has produced no first line this long after the request.
    hedge_ms: int = _int("HEDGE_MS", 1200)

    @property
    def llm_configured(self) -> bool:
        return bool(self.gemini_key)

    # Optional separate model for the post-session rubric evaluation (default: GEMINI_MODEL).
    gemini_eval_model: str = os.getenv("GEMINI_EVAL_MODEL", "")

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_key)

    @property
    def eval_model(self) -> str:
        return self.gemini_eval_model or self.gemini_model


settings = Settings()
