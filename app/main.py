"""FastAPI app: static SPA, history REST API, and the live /ws endpoint."""

import base64
import binascii
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import db, evaluation, llm
from .config import settings
from .profile import load_profile
from .session import LiveSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("copilot")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.conn()
    # Build the HTTP clients now: creating them (SSL context setup) blocks for ~1 s on
    # Windows, which must not happen inside a live session's event loop.
    if settings.llm_configured:
        llm.client()
    if settings.groq_configured:
        llm.groq_client()
        log.info("Groq hedge on: %s after %d ms", settings.groq_model, settings.hedge_ms)
    if settings.llm_configured:
        log.info("Using Gemini model %s", settings.gemini_model)
    else:
        log.warning("GEMINI_API_KEY not set in .env; translation and suggestions are disabled")
    yield


app = FastAPI(title="Live English Copilot", lifespan=lifespan)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "llm_configured": settings.llm_configured,
        "model": settings.gemini_model,
    }


@app.get("/api/sessions")
def sessions() -> list[dict]:
    return db.list_sessions()


@app.get("/api/sessions/{sid}")
def session_detail(sid: str) -> dict:
    s = db.get_session(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    return s


@app.post("/api/sessions/{sid}/summary")
async def session_summary(sid: str, refresh: bool = False) -> dict:
    s = db.get_session(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    if s["summary"] and not refresh:
        return s["summary"]
    if not settings.llm_configured:
        raise HTTPException(503, "GEMINI_API_KEY is not set in .env")
    if not any(t["text_en"].strip() for t in s["turns"]):
        raise HTTPException(400, "Session has no transcript yet")
    try:
        summary = await llm.summarize_session(load_profile(), s)
    except llm.RateLimited as e:
        wait = f" Try again in ~{int(e.retry_in)}s." if e.retry_in else " Wait a moment."
        raise HTTPException(429, "Gemini free-tier rate limit hit." + wait) from e
    except Exception as e:
        log.exception("Summary failed")
        raise HTTPException(502, f"Summary failed: {e}") from e
    db.save_summary(sid, summary)
    return summary


@app.get("/api/sessions/{sid}/evaluation")
def session_evaluation(sid: str) -> dict:
    return {"evaluation": db.latest_evaluation(sid)}


@app.post("/api/sessions/{sid}/evaluation")
async def evaluate_session(sid: str, request: Request) -> dict:
    """Body (optional): {"clips": [{"text": "...", "wav_b64": "..."}]} - WAV clips of the
    user's own turns for the pronunciation score. JSON (not multipart) on purpose: the body is
    held in memory, while multipart uploads can spill to a temp file on disk."""
    s = db.get_session(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    if not settings.llm_configured:
        raise HTTPException(503, "GEMINI_API_KEY is not set in .env")
    body: dict = {}
    if (await request.body()).strip():
        body = await request.json()
    clips = []
    for c in (body.get("clips") or [])[: evaluation.MAX_CLIPS]:
        try:
            clips.append({"text": str(c.get("text", "")), "wav": base64.b64decode(c["wav_b64"])})
        except (KeyError, ValueError, binascii.Error, TypeError):
            continue
    try:
        result = await evaluation.evaluate_session(s, load_profile(), clips)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except llm.RateLimited as e:
        wait = f" Try again in ~{int(e.retry_in)}s." if e.retry_in else " Wait a moment."
        raise HTTPException(429, "Gemini free-tier rate limit hit." + wait) from e
    except Exception as e:
        log.exception("Evaluation failed")
        raise HTTPException(502, f"Evaluation failed: {e}") from e
    finally:
        clips.clear()  # drop audio references as soon as we're done
    db.save_evaluation(sid, result)
    return {"evaluation": result}


@app.get("/api/evaluations/trend")
def evaluations_trend(limit: int = 10) -> dict:
    return {"trend": db.evaluation_trend(max(1, min(limit, 50)))}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await LiveSession(ws).run()


app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")
