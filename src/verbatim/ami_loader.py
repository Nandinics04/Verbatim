from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from verbatim.chunking import chunk_meeting
from verbatim.corpus import project_root
from verbatim.models import Chunk, Meeting, Turn


def ami_words_dir(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "data" / "ami" / "ami_public_manual_1.6.2" / "words"


def load_es2004a(root: Path | None = None) -> tuple[Meeting, list[Chunk], dict]:
    words_dir = ami_words_dir(root)
    if not (words_dir / "ES2004a.A.words.xml").exists():
        raise FileNotFoundError(
            "AMI ES2004a not found. Download ami_public_manual_1.6.2 into data/ami/."
        )

    words: list[dict] = []
    for speaker in "ABCD":
        tree = ET.parse(words_dir / f"ES2004a.{speaker}.words.xml")
        for element in tree.iter():
            if not element.tag.endswith("w") or element.attrib.get("punc") == "true":
                continue
            start = element.attrib.get("starttime")
            end = element.attrib.get("endtime")
            text = (element.text or "").strip()
            if not start or not end or not text:
                continue
            words.append(
                {
                    "speaker": speaker,
                    "start_ms": int(float(start) * 1000),
                    "end_ms": int(float(end) * 1000),
                    "text": text,
                }
            )

    words.sort(key=lambda word: (word["start_ms"], word["end_ms"]))
    groups: list[list[dict]] = []
    for word in words:
        gap = word["start_ms"] - groups[-1][-1]["end_ms"] if groups else 0
        if (
            not groups
            or word["speaker"] != groups[-1][-1]["speaker"]
            or gap > 700
        ):
            groups.append([word])
        else:
            groups[-1].append(word)

    meeting = Meeting.model_validate(
        {
            "meeting_id": "ES2004a",
            "turns": [
                {
                    "turn_id": f"w{number}",
                    "speaker": group[0]["speaker"],
                    "start_ms": group[0]["start_ms"],
                    "end_ms": group[-1]["end_ms"],
                    "text": " ".join(word["text"] for word in group),
                }
                for number, group in enumerate(groups, start=1)
            ],
            "records": [],
        }
    )
    chunks = chunk_meeting(meeting)
    meta = {
        "id": "ES2004a",
        "title": "AMI ES2004a",
        "group": "AMI Corpus",
        "source_type": "ami",
        "subtitle": f"{len(meeting.turns)} turns",
        "enabled": True,
    }
    return meeting, chunks, meta
