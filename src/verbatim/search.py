from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from rank_bm25 import BM25Okapi

from verbatim.chunking import searchable, tokenize
from verbatim.models import Chunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        # Index turn + topic windows (and records/sections). Topic windows carry
        # overlapping wrap-up context that single turns alone often miss.
        self.chunks = list(searchable(chunks))
        corpus = [tokenize(chunk.text) for chunk in self.chunks]
        self.engine = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if self.engine is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.engine.get_scores(tokens)
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        positive = [
            (chunk, float(score))
            for chunk, score in ranked
            if score > 0
        ]
        if positive:
            return positive[:k]

        # Tiny corpora (e.g. one enabled doc) make BM25 IDF non-positive for
        # in-document terms, so every score can be <= 0. Fall back to overlap.
        query_terms = set(tokens)
        overlap: list[tuple[Chunk, float]] = []
        for chunk in self.chunks:
            bag = set(tokenize(chunk.text))
            # Also score ids/citation paths so titles like refund-policy count.
            bag.update(tokenize(chunk.chunk_id))
            for key in ("section_path", "title", "doc_id", "meeting_id", "file_name"):
                value = chunk.citation.get(key)
                if isinstance(value, str):
                    bag.update(tokenize(value))
            hits = len(query_terms & bag)
            if hits:
                overlap.append((chunk, float(hits)))
        overlap.sort(key=lambda pair: pair[1], reverse=True)
        if overlap:
            return overlap[:k]
        return []


def cosine_scores(query: np.ndarray, documents: np.ndarray) -> np.ndarray:
    query_norm = query / (np.linalg.norm(query) + 1e-9)
    document_norms = np.linalg.norm(documents, axis=1, keepdims=True) + 1e-9
    return (documents / document_norms) @ query_norm


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def fit_word_budget(
    ranked: list[Chunk],
    limit: int = 4,
    budget: int = 80,
) -> list[Chunk]:
    kept: list[Chunk] = []
    used = 0
    for chunk in ranked:
        cost = len(tokenize(chunk.text))
        if kept and used + cost > budget:
            continue
        kept.append(chunk)
        used += cost
        if len(kept) >= limit:
            break
    return kept


def vector_search(
    chunks: list[Chunk],
    query: str,
    document_vectors: np.ndarray,
    embed_query,
    k: int = 5,
) -> list[Chunk]:
    chosen = searchable(chunks)
    if not chosen:
        return []
    query_vector = np.array(embed_query(query))
    scores = cosine_scores(query_vector, document_vectors)
    order = np.argsort(-scores)
    return [chosen[int(i)] for i in order[:k]]


def rerank(
    question: str,
    fused_ids: list[str],
    chunks_by_id: dict[str, Chunk],
    reranker: Any,
    limit: int = 6,
    queries: list[str] | None = None,
) -> list[Chunk]:
    # Pull a wide fused pool into the cross-encoder, then keep a tight top-k.
    candidates = [
        chunks_by_id[chunk_id]
        for chunk_id in fused_ids[:40]
        if chunk_id in chunks_by_id
    ]
    if not candidates:
        return []
    # Score against original + expansions; keep max per chunk so transcript-
    # native phrasings can surface wrap-up / assignment spans.
    score_queries = [question]
    for query in queries or []:
        if query and query not in score_queries:
            score_queries.append(query)
        if len(score_queries) >= 3:
            break
    best = np.full(len(candidates), -1e9, dtype=np.float64)
    for query in score_queries:
        pairs = [(query, chunk.text) for chunk in candidates]
        scores = np.array(reranker.predict(pairs), dtype=np.float64)
        best = np.maximum(best, scores)
    order = np.argsort(-best)
    ranked = [candidates[int(i)] for i in order]

    # Prefer precise turn spans when a topic window duplicates the same region.
    diversified: list[Chunk] = []
    seen_spans: set[str] = set()
    for chunk in ranked:
        span_key = chunk.citation.get("span_id") or chunk.chunk_id
        turn_keys = chunk.citation.get("span_ids") or [span_key]
        overlap = sum(1 for key in turn_keys if key in seen_spans)
        if chunk.unit == "topic" and overlap >= max(1, len(turn_keys) - 1):
            continue
        diversified.append(chunk)
        for key in turn_keys:
            if isinstance(key, str):
                seen_spans.add(key)
        if len(diversified) >= limit:
            break
    return diversified
