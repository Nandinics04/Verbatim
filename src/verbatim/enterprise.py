from __future__ import annotations

import json
from pathlib import Path

from verbatim.chunking import chunk_document
from verbatim.corpus import project_root
from verbatim.models import Chunk, Document


def slice_cache_path(root: Path | None = None) -> Path:
    root = root or project_root()
    path = root / "data" / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path / "enterpriserag_qst0004_slice.json"


def load_enterprise_slice(root: Path | None = None, force: bool = False) -> tuple[list[Chunk], list[dict], dict]:
    cache = slice_cache_path(root)
    if cache.exists() and not force:
        payload = json.loads(cache.read_text(encoding="utf-8"))
        return _from_payload(payload)

    try:
        from datasets import load_dataset
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"datasets unavailable: {exc}") from exc

    bench_questions = load_dataset(
        "onyx-dot-app/EnterpriseRAG-Bench",
        "questions",
        split="test",
    )
    meeting_questions = [
        row for row in bench_questions if "fireflies" in row["source_types"]
    ]
    if not meeting_questions:
        raise RuntimeError("No Fireflies questions found in EnterpriseRAG-Bench")
    sample = meeting_questions[0]
    needed = set(sample["expected_doc_ids"])

    found: dict = {}
    noise: list = []
    documents = load_dataset(
        "onyx-dot-app/EnterpriseRAG-Bench",
        "documents",
        split="test",
        streaming=True,
    )
    for row in documents:
        if row["doc_id"] in needed:
            found[row["doc_id"]] = {
                "doc_id": row["doc_id"],
                "source_type": row["source_type"],
                "title": row["title"] or row["source_type"],
                "content": row["content"] or "",
            }
        elif row["source_type"] in {"fireflies", "confluence", "slack"} and len(noise) < 200:
            noise.append(
                {
                    "doc_id": row["doc_id"],
                    "source_type": row["source_type"],
                    "title": row["title"] or row["source_type"],
                    "content": row["content"] or "",
                }
            )
        if len(found) == len(needed) and len(noise) == 200:
            break

    payload = {
        "question": {
            "question_id": sample["question_id"],
            "question": sample["question"],
            "expected_doc_ids": list(needed),
        },
        "documents": list(found.values()) + noise,
    }
    cache.write_text(json.dumps(payload), encoding="utf-8")
    return _from_payload(payload)


def _from_payload(payload: dict) -> tuple[list[Chunk], list[dict], dict]:
    chunks: list[Chunk] = []
    catalog: list[dict] = []
    for row in payload["documents"]:
        pieces = [
            piece.strip()
            for piece in (row["content"] or "").split("\n\n")
            if piece.strip()
        ]
        for number, piece in enumerate(pieces or [row["content"] or ""], start=1):
            document = Document(
                doc_id=row["doc_id"],
                source_type=row["source_type"],
                title=row["title"],
                text=piece,
                section_path=f"{row['source_type']}-{number}",
            )
            chunks.append(chunk_document(document))
        catalog.append(
            {
                "id": row["doc_id"],
                "title": row["title"][:80],
                "group": "EnterpriseRAG-Bench",
                "source_type": row["source_type"],
                "subtitle": row["source_type"],
                "enabled": True,
            }
        )
    info = payload.get("question", {})
    return chunks, catalog, info
