"""User profile (profile.json, falls back to profile.example.json)."""

import json
import logging
from typing import Any

from .config import settings

log = logging.getLogger(__name__)


def load_profile() -> dict[str, Any]:
    """Re-read on every call so edits apply to the next session without a restart."""
    path = settings.profile_path
    if not path.exists():
        log.warning("profile.json not found, using profile.example.json")
        path = settings.profile_example_path
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.error("Could not read %s: %s", path, e)
        return {}
    return {k: v for k, v in data.items() if not k.startswith("_")}


def profile_as_text(profile: dict[str, Any]) -> str:
    lines = []
    for k, v in profile.items():
        label = k.replace("_", " ")
        if isinstance(v, list):
            v = "; ".join(str(x) for x in v)
        lines.append(f"- {label}: {v}")
    return "\n".join(lines) or "- (no profile provided)"
