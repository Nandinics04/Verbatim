from __future__ import annotations

import json
from pathlib import Path

from verbatim.chunking import chunk_document, chunk_meeting
from verbatim.models import Chunk, Document, Meeting


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "scenario" / "meeting.json").exists():
            return parent
    return Path.cwd()


def load_northwind(root: Path | None = None) -> tuple[Meeting, Document, list[Chunk]]:
    root = root or project_root()
    scenario = root / "data" / "scenario"
    raw_meeting = json.loads((scenario / "meeting.json").read_text(encoding="utf-8"))
    meeting = Meeting.model_validate(raw_meeting)
    wiki = Document(
        doc_id="refund-policy",
        source_type="wiki",
        title="Refund policy",
        text="A refund over $200 needs a manager",
        section_path="Standard limit",
    )
    chunks = chunk_meeting(meeting) + [chunk_document(wiki)]
    return meeting, wiki, chunks


def document_catalog(meeting: Meeting, wiki: Document) -> list[dict]:
    return [
        {
            "id": wiki.doc_id,
            "title": wiki.title,
            "group": "Policy",
            "source_type": wiki.source_type,
            "subtitle": wiki.section_path,
            "enabled": True,
        },
        {
            "id": meeting.meeting_id,
            "title": "2026-03-12 Refund Review",
            "group": "Meeting Transcripts",
            "source_type": "meeting",
            "subtitle": f"{len(meeting.turns)} turns",
            "enabled": True,
        },
    ]


def filter_chunks(chunks: list[Chunk], enabled_ids: set[str] | None) -> list[Chunk]:
    # None = all sources. Empty set = nothing enabled (caller chose none).
    if enabled_ids is None:
        return chunks
    if not enabled_ids:
        return []
    kept: list[Chunk] = []
    for chunk in chunks:
        citation = chunk.citation
        ids = {
            citation.get("doc_id"),
            citation.get("meeting_id"),
            citation.get("file_id"),
        }
        if ids & enabled_ids:
            kept.append(chunk)
    return kept
