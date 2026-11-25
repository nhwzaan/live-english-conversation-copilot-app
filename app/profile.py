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


def _fmt(v: Any) -> str:
    if isinstance(v, list):
        return "; ".join(str(x) for x in v if str(x).strip())
    return str(v)


def _empty(v: Any) -> bool:
    if isinstance(v, dict):
        return all(_empty(x) for k, x in v.items() if not str(k).startswith("_"))
    if isinstance(v, list):
        return not any(str(x).strip() for x in v)
    return not str(v).strip()


def profile_as_text(profile: dict[str, Any]) -> str:
    """Flatten the profile into prompt bullets. Nested sections (personal_context and its
    "takes") become indented sub-bullets; empty fields are skipped so placeholders in an
    unfilled profile never reach the model as if they were facts."""
    lines: list[str] = []

    def walk(d: dict[str, Any], depth: int) -> None:
        for k, v in d.items():
            if k.startswith("_") or _empty(v):
                continue
            label = k.replace("_", " ")
            pad = "  " * depth
            if isinstance(v, dict):
                lines.append(f"{pad}- {label}:")
                walk(v, depth + 1)
            else:
                lines.append(f"{pad}- {label}: {_fmt(v)}")

    walk(profile, 0)
    if not profile.get("personal_context") or _empty(profile["personal_context"]):
        lines.append("- personal context: (none provided - do not invent personal details)")
    return "\n".join(lines) or "- (no profile provided)"
