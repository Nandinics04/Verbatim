from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from verbatim.ami_loader import load_es2004a
from verbatim.auth import (
    AuthUser,
    LoginRequest,
    ensure_users_file,
    login,
    logout,
    require_permission,
    require_user,
)
from verbatim.corpus import project_root
from verbatim.engine import get_engine
from verbatim.enterprise import load_enterprise_slice
from verbatim.speech import (
    AUDIO_SUFFIXES,
    diarize_wav,
    ingest_meeting_json,
    load_persisted_transcripts,
    persist_transcript,
    save_temp_audio,
    torch_blocked,
    transcribe_wav,
)
from verbatim.uploads import ingest_pdf, save_upload, uploads_dir

load_dotenv()


def _cors_origins() -> list[str]:
    defaults = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    extra = os.environ.get("VERBATIM_CORS_ORIGINS", "")
    for origin in extra.split(","):
        origin = origin.strip()
        if origin and origin not in defaults:
            defaults.append(origin)
    return defaults


def _web_dist() -> Path | None:
    configured = os.environ.get("VERBATIM_WEB_DIST", "").strip()
    candidates = []
    if configured:
        candidates.append(Path(configured))
    candidates.append(project_root() / "web" / "dist")
    candidates.append(Path("/app/web/dist"))
    for path in candidates:
        if (path / "index.html").is_file():
            return path
    return None


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    enabled_doc_ids: list[str] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_users_file()
    engine = get_engine()
    for _meeting, chunks, meta in load_persisted_transcripts():
        engine.add_chunks(chunks, meta, replace_doc_id=meta["id"])
    yield


app = FastAPI(title="Verbatim", version="0.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _cleanup_temp(path: Path) -> None:
    path.unlink(missing_ok=True)
    parent = path.parent
    if parent.name.startswith("verbatim-audio-"):
        try:
            parent.rmdir()
        except OSError:
            pass


@app.get("/api/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {"status": "ok", **engine.status()}


@app.post("/api/auth/login")
def auth_login(body: LoginRequest) -> dict[str, Any]:
    return login(body.username, body.password)


@app.get("/api/auth/me")
def auth_me(user: Annotated[AuthUser, Depends(require_user)]) -> dict[str, Any]:
    return {"user": user.model_dump(), "status": get_engine().status()}


@app.post("/api/auth/logout")
def auth_logout(user: Annotated[AuthUser, Depends(require_user)]) -> dict[str, str]:
    return logout(user)


@app.get("/api/documents")
def documents(
    user: Annotated[AuthUser, Depends(require_permission("documents"))],
) -> dict[str, Any]:
    return {"documents": get_engine().documents(), "user": user.username, "role": user.role}


@app.post("/api/ask")
def ask(
    body: AskRequest,
    user: Annotated[AuthUser, Depends(require_permission("ask"))],
) -> dict[str, Any]:
    result = get_engine().ask(body.question, body.enabled_doc_ids)
    result["user"] = user.username
    result["role"] = user.role
    return result


@app.post("/api/upload/pdf")
async def upload_pdf(
    user: Annotated[AuthUser, Depends(require_permission("upload"))],
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported")
    content = await file.read()
    path = save_upload(file.filename, content)
    try:
        doc_id, chunks, meta = ingest_pdf(path, title=file.filename)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc
    if not chunks:
        raise HTTPException(status_code=400, detail="PDF had no extractable text")
    get_engine().add_pdf(chunks, meta, meta.pop("pages"))
    return {"document": meta, "chunks": len(chunks), "user": user.username}


@app.get("/api/files/{file_id}")
def get_file(
    file_id: str,
    user: Annotated[AuthUser, Depends(require_permission("documents"))],
):
    matches = list(uploads_dir().glob(f"{file_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="File not found")
    path = matches[0]
    media = "application/pdf" if path.suffix.lower() == ".pdf" else "application/octet-stream"
    return FileResponse(path, media_type=media, filename=path.name)


@app.get("/api/pdf/{file_id}/page/{page}")
def pdf_page(
    file_id: str,
    page: int,
    user: Annotated[AuthUser, Depends(require_permission("documents"))],
) -> dict[str, Any]:
    pages = get_engine().pdf_pages.get(file_id)
    if not pages:
        raise HTTPException(status_code=404, detail="PDF not indexed")
    if page < 1 or page > len(pages):
        raise HTTPException(status_code=404, detail="Page out of range")
    return {
        "file_id": file_id,
        "page": page,
        "page_count": len(pages),
        "text": pages[page - 1],
    }


@app.post("/api/corpora/ami")
def load_ami(
    user: Annotated[AuthUser, Depends(require_permission("corpora"))],
) -> dict[str, Any]:
    try:
        meeting, chunks, meta = load_es2004a()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    get_engine().add_chunks(chunks, meta, replace_doc_id=meta["id"])
    return {
        "document": meta,
        "turns": len(meeting.turns),
        "chunks": len(chunks),
        "user": user.username,
    }


@app.post("/api/corpora/enterprise")
def load_enterprise(
    user: Annotated[AuthUser, Depends(require_permission("corpora"))],
) -> dict[str, Any]:
    try:
        chunks, catalog, info = load_enterprise_slice()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    get_engine().add_corpus(chunks, catalog)
    return {
        "documents": len(catalog),
        "chunks": len(chunks),
        "question": info,
        "user": user.username,
    }


@app.post("/api/speech/transcribe")
async def speech_transcribe(
    user: Annotated[AuthUser, Depends(require_permission("speech"))],
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    suffix = Path(file.filename).suffix.lower()
    if suffix == ".json":
        raise HTTPException(
            status_code=400,
            detail="That is a JSON transcript. Use Upload meeting JSON instead.",
        )
    if suffix == ".pdf":
        raise HTTPException(
            status_code=400,
            detail="That is a PDF. Use Upload PDF instead.",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty audio file")
    # Reject obvious non-audio payloads early (e.g. HTML error pages saved as .wav).
    from verbatim.speech import _looks_like_html

    if _looks_like_html(content):
        raise HTTPException(
            status_code=400,
            detail=(
                "Uploaded file is not audio — it looks like an HTML webpage. "
                "Please choose a real .wav/.mp3/.m4a recording."
            ),
        )
    filename = file.filename if suffix else f"{file.filename}.wav"
    if suffix and suffix not in AUDIO_SUFFIXES:
        filename = file.filename
    path = save_temp_audio(filename, content)
    try:
        meeting, chunks, meta = transcribe_wav(path)
        diarization: dict[str, Any] | None = None
        try:
            diarization = diarize_wav(path)
        except Exception as exc:  # noqa: BLE001
            # Transcription should still succeed when diarization is unavailable.
            diarization = {"segments": [], "engine": "unavailable", "warning": str(exc)}
        persist_transcript(meeting, meta)
        get_engine().add_chunks(chunks, meta, replace_doc_id=meta["id"])
        return {
            "document": meta,
            "turns": [
                {
                    "turn_id": turn.turn_id,
                    "speaker": turn.speaker,
                    "start_ms": turn.start_ms,
                    "end_ms": turn.end_ms,
                    "text": turn.text,
                }
                for turn in meeting.turns
            ],
            "chunks": len(chunks),
            "diarization": diarization,
            "speech": get_engine().status().get("speech"),
            "user": user.username,
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _cleanup_temp(Path(path))


@app.post("/api/upload/meeting")
async def upload_meeting_json(
    user: Annotated[AuthUser, Depends(require_permission("upload"))],
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".json"):
        raise HTTPException(status_code=400, detail="Upload a meeting JSON transcript")
    content = await file.read()
    path = save_temp_audio(file.filename, content)
    try:
        meeting, chunks, meta = ingest_meeting_json(path, title=file.filename)
        persist_transcript(meeting, meta)
        get_engine().add_chunks(chunks, meta, replace_doc_id=meta["id"])
        return {
            "document": meta,
            "turns": len(meeting.turns),
            "chunks": len(chunks),
            "user": user.username,
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid meeting JSON: {exc}") from exc
    finally:
        _cleanup_temp(path)


@app.post("/api/speech/diarize")
async def speech_diarize(
    user: Annotated[AuthUser, Depends(require_permission("speech"))],
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty audio file")
    path = save_temp_audio(file.filename, content)
    try:
        result = diarize_wav(path)
        return {
            "segments": result["segments"],
            "engine": result["engine"],
            "warning": result.get("warning"),
            "torch_blocked": torch_blocked(),
            "user": user.username,
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _cleanup_temp(path)


def _mount_spa(application: FastAPI) -> None:
    """Serve the Vite build from the same origin as /api when web/dist exists."""
    dist = _web_dist()
    if dist is None:
        return

    assets = dist / "assets"
    if assets.is_dir():
        application.mount("/assets", StaticFiles(directory=assets), name="assets")

    @application.get("/")
    async def spa_index() -> FileResponse:
        return FileResponse(dist / "index.html")

    @application.get("/{full_path:path}")
    async def spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        root = dist.resolve()
        candidate = (dist / full_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return FileResponse(dist / "index.html")
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(dist / "index.html")


_mount_spa(app)
