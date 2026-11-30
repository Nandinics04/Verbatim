from __future__ import annotations

import re

from verbatim.models import Chunk, Document, Meeting, Turn

_TARGET_SPAN_MS = 18_000
_MAX_SPAN_MS = 25_000
_WINDOW_TURNS = 3
_WINDOW_OVERLAP = 1


def format_ms(ms: int) -> str:
    total_seconds = max(0, ms) // 1000
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def meeting_label(meeting_id: str) -> str:
    """Short meeting name for chunk headers (ES2008a from audio-ES2008a.Mix-Headset)."""
    name = meeting_id
    if name.startswith("audio-"):
        name = name[6:]
    for suffix in (".Mix-Headset", ".Headset", ".wav", ".mp3", ".m4a", ".webm"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name or meeting_id


def _source_header(meeting_id: str, start_ms: int) -> str:
    return f"[Meeting: {meeting_label(meeting_id)} | Timestamp: {format_ms(start_ms)}]"


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _pack_turn_spans(turn: Turn) -> list[tuple[str, int, int, str]]:
    """Split long diarization turns into ~15–20s sentence packs for embedding."""
    duration = max(turn.end_ms - turn.start_ms, 1)
    text = turn.text.strip()
    if not text:
        return []
    if duration <= _MAX_SPAN_MS and len(text) <= 700:
        return [(turn.turn_id, turn.start_ms, turn.end_ms, text)]

    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [(turn.turn_id, turn.start_ms, turn.end_ms, text)]

    total_chars = sum(len(sentence) for sentence in sentences) or 1
    target_chars = max(140, int(total_chars * _TARGET_SPAN_MS / duration))

    packs: list[tuple[str, int, int, str]] = []
    cursor = 0
    pack_index = 1
    while cursor < len(sentences):
        char_count = 0
        end = cursor
        while end < len(sentences):
            next_len = len(sentences[end])
            if end > cursor and char_count + next_len > target_chars:
                break
            char_count += next_len
            end += 1
            # Soft cap: don't swallow the whole turn in one pack.
            if char_count >= target_chars and end < len(sentences):
                break
        if end == cursor:
            end = cursor + 1

        before = sum(len(sentences[i]) for i in range(0, cursor))
        after = before + sum(len(sentences[i]) for i in range(cursor, end))
        start_ms = turn.start_ms + int(duration * before / total_chars)
        end_ms = turn.start_ms + int(duration * after / total_chars)
        end_ms = max(end_ms, start_ms + 1)
        span_id = f"{turn.turn_id}s{pack_index}"
        packs.append(
            (
                span_id,
                start_ms,
                end_ms,
                " ".join(sentences[cursor:end]).strip(),
            )
        )
        pack_index += 1
        cursor = end
    return packs


def chunk_meeting(meeting: Meeting) -> list[Chunk]:
    turn_chunks: list[Chunk] = []
    for turn in meeting.turns:
        spans = _pack_turn_spans(turn)
        for span_id, start_ms, end_ms, span_text in spans:
            stamp = format_ms(start_ms)
            header = _source_header(meeting.meeting_id, start_ms)
            body = f"{turn.speaker} ({stamp}): {span_text}"
            turn_chunks.append(
                Chunk(
                    chunk_id=f"turn:{meeting.meeting_id}:{span_id}",
                    text=f"{header}\n{body}",
                    source_type="meeting",
                    unit="turn",
                    citation={
                        "meeting_id": meeting.meeting_id,
                        "turn_id": turn.turn_id,
                        "span_id": span_id,
                        "speaker": turn.speaker,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "timestamp": stamp,
                        "file_name": meeting_label(meeting.meeting_id),
                    },
                )
            )

    topic_chunks: list[Chunk] = []
    stride = max(1, _WINDOW_TURNS - _WINDOW_OVERLAP)
    if turn_chunks:
        starts = list(range(0, len(turn_chunks), stride))
        # Ensure the final spans are covered even when the last window is short.
        last_start = max(0, len(turn_chunks) - _WINDOW_TURNS)
        if last_start not in starts:
            starts.append(last_start)
        seen: set[str] = set()
        for start in starts:
            group = turn_chunks[start : start + _WINDOW_TURNS]
            if len(group) < 2 and len(turn_chunks) >= 2:
                continue
            if not group:
                continue
            first = group[0].citation["span_id"]
            last = group[-1].citation["span_id"]
            chunk_id = f"topic:{meeting.meeting_id}:{first}-{last}"
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            start_ms = int(group[0].citation["start_ms"])
            header = _source_header(meeting.meeting_id, start_ms)
            # Body lines already include speaker stamps; strip duplicate headers.
            bodies: list[str] = []
            for chunk in group:
                line = chunk.text
                if "\n" in line:
                    line = line.split("\n", 1)[1]
                bodies.append(line)
            topic_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=header + "\n" + "\n".join(bodies),
                    source_type="meeting",
                    unit="topic",
                    citation={
                        "meeting_id": meeting.meeting_id,
                        "turn_ids": [chunk.citation["turn_id"] for chunk in group],
                        "span_ids": [chunk.citation["span_id"] for chunk in group],
                        "start_ms": start_ms,
                        "end_ms": int(group[-1].citation["end_ms"]),
                        "timestamp": format_ms(start_ms),
                        "file_name": meeting_label(meeting.meeting_id),
                    },
                )
            )

    record_chunks: list[Chunk] = []
    for record in meeting.records:
        joined = "-".join(record.turn_ids)
        record_chunks.append(
            Chunk(
                chunk_id=f"record:{meeting.meeting_id}: {record.kind}:{joined}",
                text=f"{record.kind} by {record.owner}: {record.text}",
                source_type="meeting",
                unit="record",
                citation={
                    "meeting_id": meeting.meeting_id,
                    "kind": record.kind,
                    "owner": record.owner,
                    "turn_ids": record.turn_ids,
                },
            )
        )

    return turn_chunks + topic_chunks + record_chunks


def chunk_document(document: Document) -> Chunk:
    slug = document.section_path.lower().replace(" ", "-")
    return Chunk(
        chunk_id=f"section:{document.doc_id}:{slug}",
        text=f"{document.section_path}: {document.text}",
        source_type=document.source_type,
        unit="section",
        citation={
            "doc_id": document.doc_id,
            "section_path": document.section_path,
        },
    )


def searchable(chunks: list[Chunk]) -> list[Chunk]:
    # Include overlapping topic windows so wrap-up / next-meeting context is
    # retrievable; single-turn spans stay available for precise citations.
    return [chunk for chunk in chunks if chunk.unit in {"turn", "topic", "record", "section"}]
