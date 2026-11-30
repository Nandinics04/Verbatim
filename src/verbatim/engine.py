from __future__ import annotations

import os
import threading
import time
from typing import Any

import numpy as np
from dotenv import load_dotenv

from verbatim.chunking import searchable
from verbatim.corpus import document_catalog, filter_chunks, load_northwind
from verbatim.graph import build_ask_graph
from verbatim.llm import llm_configured
from verbatim.models import Chunk
from verbatim.search import BM25Index

load_dotenv()


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name, "")).lower() in {"1", "true", "yes"}


def _configure_langsmith() -> dict[str, Any]:
    tracing = os.environ.get("LANGSMITH_TRACING") or os.environ.get("LANGCHAIN_TRACING_V2")
    api_key = os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")
    enabled = str(tracing).lower() in {"1", "true", "yes"} and bool(api_key)
    if enabled:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        if os.environ.get("LANGSMITH_API_KEY") and not os.environ.get("LANGCHAIN_API_KEY"):
            os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]
    return {
        "enabled": enabled,
        "project": os.environ.get("LANGSMITH_PROJECT") or os.environ.get("LANGCHAIN_PROJECT") or "verbatim",
    }


class SearchEngine:
    def __init__(self) -> None:
        self.meeting, self.wiki, northwind_chunks = load_northwind()
        self.all_chunks: list[Chunk] = list(northwind_chunks)
        self.catalog: list[dict] = document_catalog(self.meeting, self.wiki)
        self.pdf_pages: dict[str, list[str]] = {}
        self.langsmith = _configure_langsmith()
        self.embedder = None
        self.reranker = None
        self.hybrid_available = False
        self._load_error: str | None = None
        self._graph = None
        self._hybrid_loading = False
        self._index_lock = threading.Lock()
        # BM25 first so /api/health binds before MiniLM/reranker download.
        self._rebuild(self.all_chunks)
        self._start_hybrid_load()

    def _start_hybrid_load(self) -> None:
        # Set VERBATIM_SKIP_HYBRID=1 on small hosts to stay BM25-only and save RAM.
        if _env_flag("VERBATIM_SKIP_HYBRID"):
            self._load_error = "hybrid skipped (VERBATIM_SKIP_HYBRID)"
            return
        self._hybrid_loading = True
        thread = threading.Thread(
            target=self._load_hybrid_worker,
            name="verbatim-hybrid-load",
            daemon=True,
        )
        thread.start()

    def _load_hybrid_worker(self) -> None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            from sentence_transformers import CrossEncoder

            embedder = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
            )
            reranker = CrossEncoder("BAAI/bge-reranker-base")
            with self._index_lock:
                self.embedder = embedder
                self.reranker = reranker
                self.hybrid_available = True
                self._load_error = None
                self._rebuild(self.all_chunks)
        except Exception as exc:  # noqa: BLE001
            with self._index_lock:
                self.embedder = None
                self.reranker = None
                self.hybrid_available = False
                self._load_error = str(exc)
        finally:
            self._hybrid_loading = False

    def _rebuild(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.index = BM25Index(chunks)
        self.chunks_by_id = {chunk.chunk_id: chunk for chunk in searchable(chunks)}
        chosen = searchable(chunks)
        if self.hybrid_available and self.embedder is not None and chosen:
            self.document_vectors = np.array(
                self.embedder.embed_documents([chunk.text for chunk in chosen])
            )
        else:
            self.document_vectors = np.zeros((0, 384), dtype=np.float32)
        # Retrieval index changed — rebuild the compiled ask graph next call.
        self._graph = None

    def _ask_graph(self):
        if self._graph is None:
            self._graph = build_ask_graph(self)
        return self._graph

    def documents(self) -> list[dict]:
        return list(self.catalog)

    def status(self) -> dict[str, Any]:
        from verbatim.speech import torch_blocked

        blocked = torch_blocked()
        return {
            "mode": "hybrid" if self.hybrid_available else "bm25",
            "hybrid_loading": self._hybrid_loading,
            "langsmith": self.langsmith,
            "llm": "online" if llm_configured() else "offline",
            "chunk_count": len(self.all_chunks),
            "document_count": len(self.catalog),
            "load_error": self._load_error,
            "torch_blocked": blocked,
            "speech": "local",
            "diarization": "fallback" if blocked else "pyannote",
        }

    def _upsert_catalog(self, meta: dict) -> None:
        self.catalog = [item for item in self.catalog if item["id"] != meta["id"]]
        self.catalog.append(meta)

    def _drop_doc_ids(self, doc_ids: set[str]) -> None:
        if not doc_ids:
            return
        self.all_chunks = [
            chunk
            for chunk in self.all_chunks
            if chunk.citation.get("doc_id") not in doc_ids
            and chunk.citation.get("meeting_id") not in doc_ids
            and chunk.citation.get("file_id") not in doc_ids
        ]
        self.catalog = [item for item in self.catalog if item["id"] not in doc_ids]

    def add_chunks(self, chunks: list[Chunk], meta: dict, replace_doc_id: str | None = None) -> None:
        doc_id = replace_doc_id or meta["id"]
        with self._index_lock:
            self._drop_doc_ids({doc_id})
            self.all_chunks.extend(chunks)
            self._upsert_catalog(meta)
            self._rebuild(self.all_chunks)

    def add_corpus(self, chunks: list[Chunk], catalog: list[dict]) -> None:
        with self._index_lock:
            self._drop_doc_ids({meta["id"] for meta in catalog})
            self.all_chunks.extend(chunks)
            for meta in catalog:
                self._upsert_catalog(meta)
            self._rebuild(self.all_chunks)

    def add_pdf(self, chunks: list[Chunk], meta: dict, pages: list[str]) -> None:
        self.pdf_pages[meta["id"]] = pages
        self.add_chunks(chunks, meta, replace_doc_id=meta["id"])

    def ask(
        self,
        question: str,
        enabled_doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        if self.langsmith.get("enabled"):
            try:
                from langsmith import traceable

                @traceable(name="verbatim_ask", run_type="chain")
                def traced(q: str, enabled: list[str] | None) -> dict[str, Any]:
                    return self._ask_inner(q, enabled)

                result = traced(question, enabled_doc_ids)
                result["langsmith"] = self.langsmith
                return result
            except Exception:
                result = self._ask_inner(question, enabled_doc_ids)
                result["langsmith"] = {
                    **self.langsmith,
                    "enabled": False,
                    "error": "trace wrapper failed",
                }
                return result
        result = self._ask_inner(question, enabled_doc_ids)
        result["langsmith"] = self.langsmith
        return result

    def _ask_inner(
        self,
        question: str,
        enabled_doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        enabled = set(enabled_doc_ids) if enabled_doc_ids is not None else None
        with self._index_lock:
            active = filter_chunks(self.all_chunks, enabled)
            self._rebuild(active)
            graph = self._ask_graph()

        final = graph.invoke(
            {
                "question": question,
                "trace": [],
            }
        )
        return self._package_result(question, final)

    def _package_result(self, question: str, final: dict[str, Any]) -> dict[str, Any]:
        answer = final["answer"]
        chosen: list[Chunk] = list(final.get("chosen") or [])
        chosen_ids: list[str] = list(final.get("chosen_ids") or [])
        fused_ids: list[str] = list(final.get("fused_ids") or [])
        scores: list[float] = list(final.get("scores") or [])
        errors: list[str] = list(final.get("errors") or [])
        trace: list[dict[str, Any]] = list(final.get("trace") or [])
        mode = final.get("mode") or ("hybrid" if self.hybrid_available else "bm25")

        display_scores = scores or [
            max(10.0, 100.0 - index * 12.0) for index in range(len(chosen))
        ]
        catalog_by_id = {item["id"]: item for item in self.catalog}
        sources = []
        for index, chunk in enumerate(chosen):
            citation = dict(chunk.citation)
            file_id = citation.get("file_id") or citation.get("doc_id")
            if file_id in self.pdf_pages and "page" in citation:
                citation["page_text"] = self.pdf_pages[file_id][int(citation["page"]) - 1]
                citation["page_count"] = len(self.pdf_pages[file_id])
            meta_id = (
                citation.get("meeting_id")
                or citation.get("doc_id")
                or citation.get("file_id")
            )
            meta = catalog_by_id.get(str(meta_id)) if meta_id else None
            if meta:
                if not citation.get("file_name") and meta.get("file_name"):
                    citation["file_name"] = meta["file_name"]
                if not citation.get("title") and meta.get("title"):
                    citation["title"] = meta["title"]
            if not citation.get("file_name"):
                meeting_id = citation.get("meeting_id")
                if isinstance(meeting_id, str) and meeting_id:
                    stem = meeting_id.removeprefix("audio-")
                    citation["file_name"] = (
                        stem
                        if stem.lower().endswith((".wav", ".mp3", ".m4a"))
                        else f"{stem}.wav"
                    )
                elif meta and meta.get("title"):
                    citation["file_name"] = str(meta["title"])
            sources.append(
                {
                    "index": index + 1,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source_type": chunk.source_type,
                    "unit": chunk.unit,
                    "citation": citation,
                    "relevance": float(display_scores[index])
                    if index < len(display_scores)
                    else 0.0,
                }
            )

        return {
            "question": question,
            "answer": answer.model_dump(),
            "chosen_ids": chosen_ids,
            "fused_ids": fused_ids[:10],
            "errors": errors,
            "trace": trace,
            "sources": sources,
            "mode": mode,
        }

    def _rerank_scores(self, question: str, chosen: list[Chunk]) -> list[float]:
        if not chosen or self.reranker is None:
            return []
        pairs = [(question, chunk.text) for chunk in chosen]
        raw = np.array(self.reranker.predict(pairs), dtype=np.float64)
        scaled = 1.0 / (1.0 + np.exp(-raw))
        return [round(float(value) * 100.0, 1) for value in scaled]


_engine: SearchEngine | None = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return _engine
