"""SQLite session history (stdlib sqlite3; writes are tiny so we call it inline)."""

import json
import sqlite3
import threading
import time
import uuid
from typing import Any

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    speaker TEXT NOT NULL,          -- 'them' | 'me'
    text_en TEXT NOT NULL DEFAULT '',
    text_vi TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    turn_id INTEGER NOT NULL REFERENCES turns(id),
    batch_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    en TEXT NOT NULL,
    vi TEXT NOT NULL,
    tone TEXT NOT NULL,
    first_token_ms INTEGER,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS suggestions_turn ON suggestions(turn_id);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    created_at REAL NOT NULL,
    fluency INTEGER,
    vocabulary INTEGER,
    grammar INTEGER,
    pronunciation INTEGER,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evaluations_session ON evaluations(session_id, id);
"""

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(settings.db_path, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        _conn = c
    return _conn


def _exec(sql: str, args: tuple = ()) -> sqlite3.Cursor:
    with _lock:
        cur = conn().execute(sql, args)
        conn().commit()
        return cur


def _rows(sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, args).fetchall()]


# --- sessions -----------------------------------------------------------------


def create_session() -> str:
    sid = uuid.uuid4().hex[:12]
    _exec("INSERT INTO sessions (id, started_at) VALUES (?, ?)", (sid, time.time()))
    return sid


def session_exists(sid: str) -> bool:
    return bool(_rows("SELECT 1 FROM sessions WHERE id = ?", (sid,)))


def end_session(sid: str) -> None:
    _exec("UPDATE sessions SET ended_at = ? WHERE id = ?", (time.time(), sid))


def list_sessions() -> list[dict[str, Any]]:
    return _rows(
        """
        SELECT s.id, s.started_at, s.ended_at, s.summary_json IS NOT NULL AS has_summary,
               (SELECT COUNT(*) FROM turns t WHERE t.session_id = s.id) AS turn_count,
               (SELECT text_en FROM turns t WHERE t.session_id = s.id AND text_en != ''
                ORDER BY id LIMIT 1) AS first_line
        FROM sessions s ORDER BY s.started_at DESC LIMIT 200
        """
    )


def get_session(sid: str) -> dict[str, Any] | None:
    rows = _rows("SELECT * FROM sessions WHERE id = ?", (sid,))
    if not rows:
        return None
    s = rows[0]
    s["summary"] = json.loads(s.pop("summary_json")) if s.get("summary_json") else None
    s["turns"] = _rows("SELECT * FROM turns WHERE session_id = ? ORDER BY id", (sid,))
    sugg = _rows("SELECT * FROM suggestions WHERE session_id = ? ORDER BY id", (sid,))
    by_turn: dict[int, list] = {}
    for g in sugg:
        by_turn.setdefault(g["turn_id"], []).append(g)
    for t in s["turns"]:
        t["suggestions"] = by_turn.get(t["id"], [])
    return s


def save_summary(sid: str, summary: dict) -> None:
    _exec(
        "UPDATE sessions SET summary_json = ? WHERE id = ?",
        (json.dumps(summary, ensure_ascii=False), sid),
    )


# --- turns --------------------------------------------------------------------


def add_turn(sid: str, speaker: str, en: str, vi: str) -> int:
    now = time.time()
    cur = _exec(
        "INSERT INTO turns (session_id, speaker, text_en, text_vi, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (sid, speaker, en, vi, now, now),
    )
    return int(cur.lastrowid)


def update_turn(turn_id: int, en: str | None, vi: str | None) -> None:
    """Update English and/or Vietnamese text; None leaves that column unchanged."""
    _exec(
        "UPDATE turns SET text_en = COALESCE(?, text_en), text_vi = COALESCE(?, text_vi), "
        "updated_at = ? WHERE id = ?",
        (en, vi, time.time(), turn_id),
    )


def set_turn_speaker(turn_id: int, speaker: str) -> None:
    _exec("UPDATE turns SET speaker = ? WHERE id = ?", (speaker, turn_id))


def get_turn(turn_id: int) -> dict[str, Any] | None:
    rows = _rows("SELECT * FROM turns WHERE id = ?", (turn_id,))
    return rows[0] if rows else None


def turns_before(sid: str, before_id: int, limit: int = 12) -> list[dict[str, Any]]:
    rows = _rows(
        "SELECT id, speaker, text_en FROM turns WHERE session_id = ? AND id < ? "
        "AND text_en != '' ORDER BY id DESC LIMIT ?",
        (sid, before_id, limit),
    )
    return list(reversed(rows))


# --- suggestions --------------------------------------------------------------


def add_suggestion(
    sid: str, turn_id: int, batch_id: str, idx: int, en: str, vi: str, tone: str, first_ms: int
) -> int:
    cur = _exec(
        "INSERT INTO suggestions (session_id, turn_id, batch_id, idx, en, vi, tone, "
        "first_token_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (sid, turn_id, batch_id, idx, en, vi, tone, first_ms, time.time()),
    )
    return int(cur.lastrowid)


# --- rubric evaluations -------------------------------------------------------

CRITERIA = ("fluency", "vocabulary", "grammar", "pronunciation")


def save_evaluation(sid: str, result: dict[str, Any]) -> None:
    scores = [(result.get(c) or {}).get("score") for c in CRITERIA]
    _exec(
        "INSERT INTO evaluations (session_id, created_at, fluency, vocabulary, grammar, "
        "pronunciation, result_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sid, time.time(), *scores, json.dumps(result, ensure_ascii=False)),
    )


def latest_evaluation(sid: str) -> dict[str, Any] | None:
    rows = _rows(
        "SELECT result_json, created_at FROM evaluations WHERE session_id = ? "
        "ORDER BY id DESC LIMIT 1",
        (sid,),
    )
    if not rows:
        return None
    result = json.loads(rows[0]["result_json"])
    result["created_at"] = rows[0]["created_at"]
    return result


def evaluation_trend(limit: int = 10) -> list[dict[str, Any]]:
    """Latest evaluation of each of the last `limit` evaluated sessions, oldest first."""
    rows = _rows(
        """
        SELECT e.session_id, s.started_at, e.fluency, e.vocabulary, e.grammar, e.pronunciation
        FROM evaluations e
        JOIN (SELECT session_id, MAX(id) AS mid FROM evaluations GROUP BY session_id) m
          ON e.id = m.mid
        JOIN sessions s ON s.id = e.session_id
        ORDER BY s.started_at DESC LIMIT ?
        """,
        (limit,),
    )
    return list(reversed(rows))
