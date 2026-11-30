from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

from verbatim.chunking import chunk_meeting
from verbatim.models import Chunk, Meeting, Turn

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac", ".mpeg", ".mpga"}

# Prefer tiny English models for latency; override with env for quality.
_DEFAULT_LOCAL_MODEL = os.environ.get("VERBATIM_WHISPER_MODEL", "base.en")
_DEFAULT_HF_MODEL = os.environ.get("VERBATIM_HF_ASR_MODEL", "openai/whisper-tiny.en")

_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_model_name: str | None = None
_hf_client = None
_asr_cache_lock = threading.Lock()
_asr_cache: dict[str, tuple[float, Meeting, list[Chunk], dict]] = {}
_ASR_CACHE_TTL_S = 600.0
_ASR_CACHE_MAX = 8


def _blocked_by_app_control(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "application control" in text
        or "winerror 4551" in text
        or "4551" in text
        or ("dll load failed" in text and "blocked" in text)
        or "torch_python.dll" in text
    )


def _wdac_message(component: str, exc: BaseException) -> str:
    return (
        f"{component} cannot load on this machine because Windows Application Control "
        f"blocked a native DLL ({exc}). "
        "Whisper audio uploads use Hugging Face cloud ASR when HF_TOKEN is set. "
        "Local pyannote/torch diarization stays unavailable under this policy."
    )


def torch_blocked() -> bool:
    cached = os.environ.get("_VERBATIM_TORCH_BLOCKED")
    if cached is not None:
        return cached == "1"
    try:
        import torch  # noqa: F401

        os.environ["_VERBATIM_TORCH_BLOCKED"] = "0"
        return False
    except Exception as exc:  # noqa: BLE001
        blocked = _blocked_by_app_control(exc)
        os.environ["_VERBATIM_TORCH_BLOCKED"] = "1" if blocked else "0"
        return blocked


def _file_digest(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _cache_get(digest: str) -> tuple[Meeting, list[Chunk], dict] | None:
    with _asr_cache_lock:
        entry = _asr_cache.get(digest)
        if not entry:
            return None
        stamped, meeting, chunks, meta = entry
        if time.monotonic() - stamped > _ASR_CACHE_TTL_S:
            _asr_cache.pop(digest, None)
            return None
        return meeting, chunks, meta


def _cache_put(digest: str, meeting: Meeting, chunks: list[Chunk], meta: dict) -> None:
    with _asr_cache_lock:
        _asr_cache[digest] = (time.monotonic(), meeting, chunks, meta)
        while len(_asr_cache) > _ASR_CACHE_MAX:
            oldest = min(_asr_cache.items(), key=lambda item: item[1][0])[0]
            _asr_cache.pop(oldest, None)


def _meeting_from_words(
    words: list[dict],
    path: Path,
    meeting_id: str | None,
    engine_label: str,
) -> tuple[Meeting, list[Chunk], dict]:
    groups: list[list[dict]] = []
    for word in words:
        if not groups or word["start_ms"] - groups[-1][-1]["end_ms"] > 700:
            groups.append([word])
        else:
            groups[-1].append(word)

    if not groups and words:
        groups = [words]

    mid = meeting_id or f"audio-{path.stem}"
    turns = [
        Turn(
            turn_id=f"a{number}",
            speaker="unknown",
            start_ms=group[0]["start_ms"],
            end_ms=group[-1]["end_ms"],
            text=" ".join(word["text"] for word in group),
        )
        for number, group in enumerate(groups, start=1)
    ]
    if not turns:
        raise RuntimeError("Transcription returned no speech")

    meeting = Meeting(meeting_id=mid, turns=turns, records=[])
    chunks = chunk_meeting(meeting)
    meta = {
        "id": mid,
        "title": path.name,
        "group": "Meeting Transcripts",
        "source_type": "audio",
        "subtitle": f"{len(turns)} turns ({engine_label})",
        "enabled": True,
        "file_name": path.name,
    }
    return meeting, chunks, meta


def _meeting_from_plain_text(
    text: str,
    path: Path,
    meeting_id: str | None,
    engine_label: str,
) -> tuple[Meeting, list[Chunk], dict]:
    pieces = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if not pieces:
        raise RuntimeError("Transcription returned empty text")
    words: list[dict] = []
    cursor = 0
    for piece in pieces:
        duration = max(1200, len(piece.split()) * 350)
        words.append(
            {
                "text": piece,
                "start_ms": cursor,
                "end_ms": cursor + duration,
            }
        )
        cursor += duration + 400
    return _meeting_from_words(words, path, meeting_id, engine_label)


def _get_local_whisper():
    global _whisper_model, _whisper_model_name
    model_name = os.environ.get("VERBATIM_WHISPER_MODEL", _DEFAULT_LOCAL_MODEL)
    with _whisper_lock:
        if _whisper_model is not None and _whisper_model_name == model_name:
            return _whisper_model
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(model_name, device="cpu", compute_type="int8")
        _whisper_model_name = model_name
        return _whisper_model


def _looks_like_html(payload: bytes) -> bool:
    sample = payload[:512].lstrip(b"\xef\xbb\xbf\r\n\t ")
    lowered = sample[:128].lower()
    return (
        lowered.startswith((b"<!do", b"<html", b"<head", b"<body", b"<?xml"))
        or b"<html" in lowered
        or b"<!doctype" in lowered
    )


def _sniff_audio(path: Path) -> str:
    """Return a coarse audio kind from magic bytes, or 'html'/'unknown'."""
    head = path.read_bytes()[:512]
    if _looks_like_html(head):
        return "html"
    prefix = head[:16]
    if prefix.startswith((b"RIFF", b"RIFX", b"RF64")):
        return "wav"
    if prefix.startswith(b"ID3") or prefix[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
        return "mp3"
    if len(prefix) >= 8 and prefix[4:8] == b"ftyp":
        return "m4a"
    if prefix.startswith(b"OggS"):
        return "ogg"
    if prefix.startswith(b"fLaC"):
        return "flac"
    if prefix.startswith(b"\x1a\x45\xdf\xa3"):  # EBML / webm / mkv
        return "webm"
    return "unknown"


def _ensure_audio_file(path: Path) -> str:
    kind = _sniff_audio(path)
    if kind == "html":
        raise RuntimeError(
            "Uploaded file is not audio — it looks like an HTML webpage "
            "(often a failed download saved as .wav/.mp3). "
            "Please upload a real audio recording (.wav, .mp3, .m4a, .webm)."
        )
    if kind == "unknown" and path.suffix.lower() not in AUDIO_SUFFIXES:
        raise RuntimeError(
            f"Unrecognized audio format for {path.name}. "
            "Upload .wav, .mp3, .m4a, .webm, .ogg, or .flac."
        )
    return kind


def _load_wav_mono_16k(path: Path):
    import numpy as np
    from scipy.io import wavfile

    if _sniff_audio(path) != "wav":
        raise RuntimeError(
            f"{path.name} is not a RIFF/WAV file; cannot use scipy wav decoder."
        )
    sample_rate, audio = wavfile.read(str(path))
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    target = 16000
    if sample_rate != target:
        audio = np.interp(
            np.linspace(0, len(audio) - 1, int(len(audio) * target / sample_rate)),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


def _segments_to_words(segments) -> list[dict]:
    words: list[dict] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue
        words.append(
            {
                "text": text,
                "start_ms": int(segment.start * 1000),
                "end_ms": int(segment.end * 1000),
            }
        )
    return words


def _run_local_whisper(whisper, audio_or_path, *, vad_filter: bool) -> list[dict]:
    segments, _ = whisper.transcribe(
        audio_or_path,
        beam_size=1,
        best_of=1,
        vad_filter=vad_filter,
        word_timestamps=False,
        condition_on_previous_text=False,
    )
    return _segments_to_words(segments)


def _transcribe_local(path: Path) -> list[dict]:
    """Local CTranslate2 Whisper — does not need torch (works under WDAC)."""
    kind = _ensure_audio_file(path)
    whisper = _get_local_whisper()
    decode_errors: list[str] = []
    # Prefer file path so PyAV can decode mp3/m4a/webm as well as wav.
    try:
        words = _run_local_whisper(whisper, str(path), vad_filter=True)
        if words:
            return words
        words = _run_local_whisper(whisper, str(path), vad_filter=False)
        if words:
            return words
    except Exception as exc:  # noqa: BLE001
        decode_errors.append(_format_asr_error(exc))
        if kind != "wav":
            raise RuntimeError(
                "Local Whisper could not decode this audio file. "
                + (" | ".join(decode_errors) if decode_errors else "")
            ) from exc

    # Wav-only fallback via scipy when PyAV path yields nothing / fails.
    if kind != "wav":
        raise RuntimeError(
            "Local Whisper returned no speech for this file. "
            "Try exporting as WAV (PCM) or a smaller clip."
        )
    audio = _load_wav_mono_16k(path)
    words = _run_local_whisper(whisper, audio, vad_filter=True)
    if words:
        return words
    return _run_local_whisper(whisper, audio, vad_filter=False)


def _format_asr_error(exc: BaseException) -> str:
    message = str(exc).strip()
    lowered = message.lower()
    if "file format b'<!do" in lowered or "only 'riff'" in lowered:
        return (
            "File is not a valid WAV/audio payload (content looks like HTML or "
            "a non-RIFF file). Re-export or re-download the recording as real audio."
        )
    if isinstance(exc, StopIteration) or not message:
        return (
            "Hugging Face has no free ASR provider for this Whisper model. "
            "Local faster-whisper is used instead when available."
        )
    if "402" in message or "payment required" in lowered:
        return (
            "Hugging Face ASR requires a paid Inference Provider. "
            "Local faster-whisper is used instead when available."
        )
    if "model not supported" in lowered:
        return (
            "Hugging Face Inference does not support this Whisper model anymore. "
            "Use local faster-whisper (WAV/MP3) or set OPENAI_API_KEY."
        )
    return message or type(exc).__name__


def _get_hf_client(provider: str | None = "hf-inference"):
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required for cloud Whisper on this machine")
    from huggingface_hub import InferenceClient

    if provider:
        try:
            return InferenceClient(token=token, provider=provider)
        except TypeError:
            return InferenceClient(token=token)
    return InferenceClient(token=token)


def _hf_asr_once(path: Path, model: str, provider: str | None):
    client = _get_hf_client(provider)
    try:
        return client.automatic_speech_recognition(path.read_bytes(), model=model)
    except TypeError:
        return client.automatic_speech_recognition(path, model=model)


def _transcribe_hf(path: Path, meeting_id: str | None = None) -> tuple[Meeting, list[Chunk], dict]:
    _ensure_audio_file(path)
    preferred = os.environ.get("VERBATIM_HF_ASR_MODEL", _DEFAULT_HF_MODEL)
    models = [
        preferred,
        "openai/whisper-tiny.en",
        "openai/whisper-base.en",
        "openai/whisper-small.en",
        "facebook/wav2vec2-base-960h",
    ]
    # Deduplicate while preserving order.
    seen: set[str] = set()
    model_list = [m for m in models if not (m in seen or seen.add(m))]
    providers: list[str | None] = ["hf-inference", None]
    errors: list[str] = []
    result = None
    used_model = preferred
    for model in model_list:
        for provider in providers:
            try:
                result = _hf_asr_once(path, model, provider)
                used_model = model
                break
            except StopIteration as exc:
                errors.append(f"{model}/{provider or 'auto'}: {_format_asr_error(exc)}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{model}/{provider or 'auto'}: {_format_asr_error(exc)}")
        if result is not None:
            break
    if result is None:
        raise RuntimeError(
            "Hugging Face ASR failed for all models. "
            + (" | ".join(errors[:4]) if errors else "no details")
        )

    text = (getattr(result, "text", None) or "").strip()
    chunks = getattr(result, "chunks", None) or []
    words: list[dict] = []
    for chunk in chunks:
        piece = (getattr(chunk, "text", None) or "").strip()
        if not piece:
            continue
        timestamps = getattr(chunk, "timestamps", None)
        if timestamps and len(timestamps) >= 2 and timestamps[0] is not None:
            start_ms = int(float(timestamps[0]) * 1000)
            end_ms = int(float(timestamps[1] or timestamps[0]) * 1000)
        else:
            start_ms = words[-1]["end_ms"] + 200 if words else 0
            end_ms = start_ms + max(800, len(piece.split()) * 350)
        words.append({"text": piece, "start_ms": start_ms, "end_ms": end_ms})

    label = f"whisper-hf:{used_model.rsplit('/', 1)[-1]}"
    if words:
        return _meeting_from_words(words, path, meeting_id, label)
    if text:
        return _meeting_from_plain_text(text, path, meeting_id, label)
    raise RuntimeError("Hugging Face ASR returned no text")


def _transcribe_openai(path: Path, meeting_id: str | None = None) -> tuple[Meeting, list[Chunk], dict]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    with path.open("rb") as handle:
        result = client.audio.transcriptions.create(
            model=os.environ.get("VERBATIM_OPENAI_ASR_MODEL", "whisper-1"),
            file=handle,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )
    words: list[dict] = []
    for segment in getattr(result, "segments", None) or []:
        piece = (getattr(segment, "text", None) or "").strip()
        if not piece:
            continue
        start = getattr(segment, "start", 0.0) or 0.0
        end = getattr(segment, "end", start) or start
        words.append(
            {
                "text": piece,
                "start_ms": int(float(start) * 1000),
                "end_ms": int(float(end) * 1000),
            }
        )
    text = (getattr(result, "text", None) or "").strip()
    if words:
        return _meeting_from_words(words, path, meeting_id, "whisper-openai")
    if text:
        return _meeting_from_plain_text(text, path, meeting_id, "whisper-openai")
    raise RuntimeError("OpenAI ASR returned no text")


def transcribe_wav(path: Path, meeting_id: str | None = None) -> tuple[Meeting, list[Chunk], dict]:
    """Transcribe audio. Prefer local faster-whisper; cloud is optional fallback."""
    # Fail fast on HTML/error-page uploads before any ASR engine runs.
    _ensure_audio_file(path)
    digest = _file_digest(path)
    cached = _cache_get(digest)
    if cached is not None:
        meeting, chunks, meta = cached
        if meeting_id and meeting.meeting_id != meeting_id:
            meeting = meeting.model_copy(update={"meeting_id": meeting_id})
            meta = {**meta, "id": meeting_id}
        return meeting, chunks, meta

    prefer_cloud = os.environ.get("VERBATIM_ASR_PREFER_CLOUD", "").strip() in {
        "1",
        "true",
        "yes",
    }
    errors: list[str] = []

    def _store(meeting: Meeting, chunks: list[Chunk], meta: dict):
        _cache_put(digest, meeting, chunks, meta)
        return meeting, chunks, meta

    # 1) Local CTranslate2 Whisper first (works even when torch DLLs are blocked).
    if not prefer_cloud:
        try:
            words = _transcribe_local(path)
            if not words:
                raise RuntimeError("Local Whisper returned no speech segments")
            meeting, chunks, meta = _meeting_from_words(
                words,
                path,
                meeting_id,
                f"whisper:{_whisper_model_name or _DEFAULT_LOCAL_MODEL}",
            )
            return _store(meeting, chunks, meta)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"local Whisper: {_format_asr_error(exc)}")
            if _blocked_by_app_control(exc):
                os.environ["_VERBATIM_TORCH_BLOCKED"] = "1"

    # 2) Optional OpenAI Whisper API.
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return _store(*_transcribe_openai(path, meeting_id))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"OpenAI ASR: {_format_asr_error(exc)}")

    # 3) Hugging Face Inference Providers (often paid / model-unavailable now).
    if os.environ.get("HF_TOKEN"):
        try:
            return _store(*_transcribe_hf(path, meeting_id))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cloud ASR: {_format_asr_error(exc)}")

    # Last chance: local even if prefer_cloud was set.
    if prefer_cloud:
        try:
            words = _transcribe_local(path)
            if not words:
                raise RuntimeError("Local Whisper returned no speech segments")
            meeting, chunks, meta = _meeting_from_words(
                words,
                path,
                meeting_id,
                f"whisper:{_whisper_model_name or _DEFAULT_LOCAL_MODEL}",
            )
            return _store(meeting, chunks, meta)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"local Whisper: {_format_asr_error(exc)}")

    joined = " | ".join(errors) if errors else "unknown error"
    raise RuntimeError(f"Transcription failed. {joined}")


def ingest_meeting_json(path: Path, title: str | None = None) -> tuple[Meeting, list[Chunk], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    meeting = Meeting.model_validate(payload)
    chunks = chunk_meeting(meeting)
    meta = {
        "id": meeting.meeting_id,
        "title": title or path.name,
        "group": "Meeting Transcripts",
        "source_type": "meeting",
        "subtitle": f"{len(meeting.turns)} turns (json)",
        "enabled": True,
        "file_name": path.name,
    }
    return meeting, chunks, meta


def transcripts_dir() -> Path:
    from verbatim.corpus import project_root

    path = project_root() / "data" / "uploads" / "transcripts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def persist_transcript(meeting: Meeting, meta: dict) -> Path:
    """Save a transcribed/uploaded meeting so it survives API restarts."""
    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", meta["id"]) or "meeting"
    path = transcripts_dir() / f"{safe_id}.json"
    payload = {
        "meta": meta,
        "meeting": meeting.model_dump(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_persisted_transcripts() -> list[tuple[Meeting, list[Chunk], dict]]:
    loaded: list[tuple[Meeting, list[Chunk], dict]] = []
    folder = transcripts_dir()
    for path in sorted(folder.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            meeting = Meeting.model_validate(payload["meeting"])
            meta = dict(payload.get("meta") or {})
            meta.setdefault("id", meeting.meeting_id)
            meta.setdefault("title", path.stem)
            meta.setdefault("group", "Meeting Transcripts")
            meta.setdefault("source_type", meta.get("source_type") or "audio")
            chunks = chunk_meeting(meeting)
            turn_spans = sum(1 for chunk in chunks if chunk.unit == "turn")
            meta.setdefault(
                "subtitle",
                f"{turn_spans} spans / {len(meeting.turns)} turns",
            )
            meta.setdefault("enabled", True)
            loaded.append((meeting, chunks, meta))
        except Exception:
            continue
    return loaded


def _diarize_pyannote(path: Path) -> list[dict]:
    import numpy as np
    import torch
    from pyannote.audio import Pipeline
    from scipy.io import wavfile

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required for pyannote")

    sample_rate, audio = wavfile.read(str(path))
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)
    if audio.ndim == 1:
        waveform = audio[None, :]
    else:
        waveform = audio.T

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=token,
    )
    output = pipeline(
        {"waveform": torch.from_numpy(waveform), "sample_rate": int(sample_rate)}
    )
    annotation = getattr(output, "speaker_diarization", output)
    segments = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        segments.append(
            {
                "start_ms": int(segment.start * 1000),
                "end_ms": int(segment.end * 1000),
                "speaker": speaker,
            }
        )
    return segments


def _diarize_energy(path: Path) -> list[dict]:
    """Torch-free speech activity segments (single speaker label)."""
    import numpy as np
    from scipy.io import wavfile

    sample_rate, audio = wavfile.read(str(path))
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    frame = max(1, int(sample_rate * 0.03))
    hop = max(1, int(sample_rate * 0.01))
    energies = []
    for start in range(0, max(1, len(audio) - frame), hop):
        window = audio[start : start + frame]
        energies.append(float(np.sqrt(np.mean(window * window) + 1e-12)))
    if not energies:
        return []
    threshold = max(float(np.median(energies)) * 1.6, float(np.max(energies)) * 0.08)
    active = [energy >= threshold for energy in energies]

    segments: list[dict] = []
    start_idx: int | None = None
    for index, is_active in enumerate(active):
        if is_active and start_idx is None:
            start_idx = index
        elif not is_active and start_idx is not None:
            start_ms = int(start_idx * hop * 1000 / sample_rate)
            end_ms = int(index * hop * 1000 / sample_rate)
            if end_ms - start_ms >= 250:
                segments.append(
                    {"start_ms": start_ms, "end_ms": end_ms, "speaker": "SPEAKER_00"}
                )
            start_idx = None
    if start_idx is not None:
        start_ms = int(start_idx * hop * 1000 / sample_rate)
        end_ms = int(len(audio) * 1000 / sample_rate)
        if end_ms - start_ms >= 250:
            segments.append(
                {"start_ms": start_ms, "end_ms": end_ms, "speaker": "SPEAKER_00"}
            )
    return segments


def _diarize_from_asr(path: Path) -> list[dict]:
    """Build speech segments from Whisper timestamps (reuses ASR cache when possible)."""
    meeting, _chunks, _meta = transcribe_wav(path)
    segments = []
    for turn in meeting.turns:
        segments.append(
            {
                "start_ms": turn.start_ms,
                "end_ms": turn.end_ms,
                "speaker": "SPEAKER_00",
                "text": turn.text,
            }
        )
    return segments


def diarize_wav(path: Path) -> dict:
    """Run pyannote when torch works; otherwise fall back without failing hard."""
    errors: list[str] = []

    if not torch_blocked():
        try:
            segments = _diarize_pyannote(path)
            return {
                "segments": segments,
                "engine": "pyannote",
                "warning": None,
            }
        except Exception as exc:  # noqa: BLE001
            if _blocked_by_app_control(exc):
                os.environ["_VERBATIM_TORCH_BLOCKED"] = "1"
            errors.append(f"pyannote: {exc}")
    else:
        errors.append("pyannote: torch blocked by Windows Application Control")

    # Prefer ASR-timed segments when HF_TOKEN is available; else energy VAD.
    if os.environ.get("HF_TOKEN") and path.suffix.lower() in AUDIO_SUFFIXES | {".wav"}:
        try:
            segments = _diarize_from_asr(path)
            if segments:
                return {
                    "segments": segments,
                    "engine": "whisper-hf",
                    "warning": (
                        "Local pyannote/torch is blocked on this machine. "
                        "Returned speech segments from cloud Whisper timestamps "
                        "(single speaker label)."
                    ),
                }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"whisper-hf: {exc}")

    if path.suffix.lower() == ".wav":
        try:
            segments = _diarize_energy(path)
            if segments:
                return {
                    "segments": segments,
                    "engine": "energy",
                    "warning": (
                        "Local pyannote/torch is blocked on this machine. "
                        "Returned energy-based speech activity as SPEAKER_00."
                    ),
                }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"energy: {exc}")

    raise RuntimeError(
        "Diarization failed. "
        + " | ".join(errors)
        + " Use Transcribe audio, or run on a machine without Application Control."
    )


def save_temp_audio(filename: str, content: bytes) -> Path:
    """Write upload bytes to a temp path that keeps the original basename."""
    suffix = Path(filename).suffix.lower() or ".wav"
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", Path(filename).name) or f"audio{suffix}"
    folder = Path(tempfile.mkdtemp(prefix="verbatim-audio-"))
    path = folder / safe_name
    path.write_bytes(content)
    return path
