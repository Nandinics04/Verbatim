from __future__ import annotations

import time
from typing import Any, TypedDict

from verbatim.citations import draft_to_cited_answer
from verbatim.llm import ground_answer, llm_configured, plan_query
from verbatim.models import Chunk, CitedAnswer, QueryPlan
from verbatim.search import reciprocal_rank_fusion, rerank, vector_search


class AskState(TypedDict, total=False):
    question: str
    plan: QueryPlan
    fused_ids: list[str]
    chosen: list[Chunk]
    chosen_ids: list[str]
    scores: list[float]
    answer: CitedAnswer
    errors: list[str]
    trace: list[dict[str, Any]]
    mode: str


def _rewrite_node(state: AskState) -> dict[str, Any]:
    started = time.perf_counter()
    plan = plan_query(state["question"])
    ms = int((time.perf_counter() - started) * 1000)
    detail = (
        f"{len(plan.sub_queries)} quer"
        f"{'y' if len(plan.sub_queries) == 1 else 'ies'}"
        + (" · LLM" if llm_configured() else " · offline")
    )
    if plan.required_aspects:
        detail += f" · {len(plan.required_aspects)} aspect(s)"
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "id": "rewrite",
            "label": "Query Rewrite",
            "status": "done",
            "ms": ms,
            "detail": detail,
        }
    )
    return {"plan": plan, "trace": trace}


def build_retrieve_node(engine: Any):
    def retrieve_node(state: AskState) -> dict[str, Any]:
        plan = state["plan"]
        question = state["question"]
        queries = list(plan.sub_queries) or [question]
        trace = list(state.get("trace") or [])
        started = time.perf_counter()

        rankings: list[list[str]] = []
        score_by_id: dict[str, float] = {}
        hybrid = (
            engine.hybrid_available
            and engine.reranker is not None
            and engine.embedder is not None
        )

        for query in queries:
            hits = engine.index.search(query, k=20)
            rankings.append([chunk.chunk_id for chunk, _ in hits])
            for chunk, score in hits:
                prev = score_by_id.get(chunk.chunk_id)
                if prev is None or float(score) > prev:
                    score_by_id[chunk.chunk_id] = float(score)
            if hybrid:
                rankings.append(
                    [
                        chunk.chunk_id
                        for chunk in vector_search(
                            engine.chunks,
                            query,
                            engine.document_vectors,
                            engine.embedder.embed_query,
                            k=20,
                        )
                    ]
                )

        fused_ids = [
            chunk_id for chunk_id, _ in reciprocal_rank_fusion(rankings)
        ] or list(score_by_id)
        fuse_ms = int((time.perf_counter() - started) * 1000)
        trace.append(
            {
                "id": "fuse",
                "label": "Hybrid Retrieval",
                "status": "done",
                "ms": fuse_ms,
                "detail": (
                    f"{len(fused_ids)} fused · {len(queries)} quer"
                    f"{'y' if len(queries) == 1 else 'ies'}"
                    if hybrid
                    else f"BM25 only · {len(queries)} quer"
                    f"{'y' if len(queries) == 1 else 'ies'}"
                ),
            }
        )

        started = time.perf_counter()
        if hybrid:
            chosen = rerank(
                question,
                fused_ids,
                engine.chunks_by_id,
                engine.reranker,
                limit=10,
                queries=queries,
            )
            scores = engine._rerank_scores(question, chosen)
            # Explicitly order by best cross-encoder score so ground_answer
            # numbers [1]..[k] with the strongest evidence first.
            ranked = sorted(
                zip(chosen, scores),
                key=lambda pair: pair[1],
                reverse=True,
            )
            chosen = [chunk for chunk, _ in ranked]
            scores = [score for _, score in ranked]
            detail = f"{len(chosen)} kept · score-ordered"
        else:
            chosen = [
                engine.chunks_by_id[chunk_id]
                for chunk_id in fused_ids[:10]
                if chunk_id in engine.chunks_by_id
            ]
            scores = [score_by_id.get(chunk.chunk_id, 0.0) for chunk in chosen]
            ranked = sorted(
                zip(chosen, scores),
                key=lambda pair: pair[1],
                reverse=True,
            )
            chosen = [chunk for chunk, _ in ranked]
            scores = [score for _, score in ranked]
            detail = "skipped (models unavailable)"
        rerank_ms = int((time.perf_counter() - started) * 1000)
        trace.append(
            {
                "id": "rerank",
                "label": "Rerank",
                "status": "done",
                "ms": rerank_ms if hybrid else 0,
                "detail": detail,
            }
        )
        return {
            "fused_ids": fused_ids,
            "chosen": chosen,
            "chosen_ids": [chunk.chunk_id for chunk in chosen],
            "scores": scores,
            "trace": trace,
            "mode": "hybrid" if hybrid else "bm25",
        }

    return retrieve_node


def _answer_node(state: AskState) -> dict[str, Any]:
    started = time.perf_counter()
    chosen = list(state.get("chosen") or [])
    plan = state["plan"]
    draft = ground_answer(
        state["question"],
        chosen,
        list(plan.required_aspects or []),
    )
    by_id = {chunk.chunk_id: chunk for chunk in chosen}
    answer = draft_to_cited_answer(draft, by_id)

    ordered_ids: list[str] = []
    for sentence in answer.sentences:
        if sentence.chunk_id in by_id and sentence.chunk_id not in ordered_ids:
            ordered_ids.append(sentence.chunk_id)

    scores = list(state.get("scores") or [])
    score_by_id = {
        chunk.chunk_id: float(scores[index]) if index < len(scores) else 0.0
        for index, chunk in enumerate(chosen)
    }

    if answer.status == "not_in_sources" and not ordered_ids:
        next_chosen: list[Chunk] = []
        next_ids: list[str] = []
        next_scores: list[float] = []
    else:
        next_chosen = [by_id[chunk_id] for chunk_id in ordered_ids if chunk_id in by_id]
        if not next_chosen and answer.status != "not_in_sources":
            next_chosen = chosen
        next_ids = [chunk.chunk_id for chunk in next_chosen]
        next_scores = [score_by_id.get(chunk_id, 0.0) for chunk_id in next_ids]

    ms = int((time.perf_counter() - started) * 1000)
    detail = answer.status
    if answer.sentences:
        detail = f"{answer.status}: {len(answer.sentences)} sentences"
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "id": "answer",
            "label": "Answer",
            "status": "done",
            "ms": ms,
            "detail": detail,
        }
    )
    return {
        "answer": answer,
        "chosen": next_chosen,
        "chosen_ids": next_ids,
        "scores": next_scores,
        "trace": trace,
    }


def build_verify_node(engine: Any):
    def verify_node(state: AskState) -> dict[str, Any]:
        from verbatim.citations import check_citations

        started = time.perf_counter()
        answer = state["answer"]
        chosen_ids = list(state.get("chosen_ids") or [])
        errors = check_citations(answer, set(chosen_ids), engine.chunks_by_id)
        ms = int((time.perf_counter() - started) * 1000)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "id": "check",
                "label": "Citation Check",
                "status": "done" if not errors else "warn",
                "ms": ms,
                "detail": "ok" if not errors else f"{len(errors)} issue(s)",
            }
        )
        return {"errors": errors, "trace": trace}

    return verify_node


def build_ask_graph(engine: Any):
    """Compile the Verbatim ask path as a LangGraph state machine."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(AskState)
    graph.add_node("rewrite", _rewrite_node)
    graph.add_node("retrieve", build_retrieve_node(engine))
    graph.add_node("answer", _answer_node)
    graph.add_node("verify", build_verify_node(engine))
    graph.set_entry_point("rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "verify")
    graph.add_edge("verify", END)
    return graph.compile()
