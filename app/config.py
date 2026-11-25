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
    speech_key: str = os.getenv("AZURE_SPEECH_KEY", "")
    speech_region: str = os.getenv("AZURE_SPEECH_REGION", "")
    openai_endpoint: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    openai_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
    openai_deployment: str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    openai_api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    segmentation_silence_ms: int = _int("SPEECH_SEGMENTATION_SILENCE_MS", 0)  # 0 = Azure default
    turn_gap_ms: int = _int("TURN_GAP_MS", 1500)
    db_path: Path = ROOT / "data" / "sessions.db"
    profile_path: Path = ROOT / "profile.json"
    profile_example_path: Path = ROOT / "profile.example.json"
    static_dir: Path = ROOT / "static"

    @property
    def speech_configured(self) -> bool:
        return bool(self.speech_key and self.speech_region)

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_endpoint and self.openai_key and self.openai_deployment)


settings = Settings()
