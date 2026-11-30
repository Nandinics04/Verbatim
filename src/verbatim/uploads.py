from __future__ import annotations

import re
import uuid
from pathlib import Path

from pypdf import PdfReader

from verbatim.chunking import chunk_document
from verbatim.corpus import project_root
from verbatim.models import Chunk, Document


def uploads_dir() -> Path:
    path = project_root() / "data" / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(name: str) -> str:
    stem = Path(name).stem.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return cleaned or "upload"


def save_upload(filename: str, content: bytes) -> Path:
    doc_id = f"{_slug(filename)}-{uuid.uuid4().hex[:8]}"
    suffix = Path(filename).suffix.lower() or ".bin"
    path = uploads_dir() / f"{doc_id}{suffix}"
    path.write_bytes(content)
    return path


def ingest_pdf(path: Path, title: str | None = None) -> tuple[str, list[Chunk], dict]:
    reader = PdfReader(str(path))
    doc_id = path.stem
    pages: list[str] = []
    chunks: list[Chunk] = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append(text)
        if not text:
            continue
        document = Document(
            doc_id=doc_id,
            source_type="pdf",
            title=title or path.name,
            text=text,
            section_path=f"Page {index}",
        )
        chunk = chunk_document(document)
        chunk.citation["page"] = index
        chunk.citation["file_name"] = path.name
        chunk.citation["file_id"] = doc_id
        chunks.append(chunk)

    meta = {
        "id": doc_id,
        "title": title or path.name,
        "group": "Uploads",
        "source_type": "pdf",
        "subtitle": f"{len(reader.pages)} pages",
        "enabled": True,
        "file_name": path.name,
        "page_count": len(reader.pages),
        "pages": pages,
    }
    return doc_id, chunks, meta
