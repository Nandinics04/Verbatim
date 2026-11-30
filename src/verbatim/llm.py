from __future__ import annotations

import os
import re
from typing import Any

from dotenv import load_dotenv

from verbatim.models import Chunk, GroundedDraft, QueryPlan, SupportingQuote

load_dotenv()


def _openrouter_api_key() -> str | None:
    return (
        os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("PRACTICE_ROOM_LLM_KEY")
        or None
    )


def llm_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY") or _openrouter_api_key())


def get_chat_model(
    temperature: float = 0.0,
    model: str | None = None,
) -> Any | None:
    """Return a LangChain chat model, or None when no API key is configured.

    Supports OpenAI and OpenRouter (OPENROUTER_API_KEY or PRACTICE_ROOM_LLM_KEY).
    """
    openrouter = _openrouter_api_key()
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openrouter and not openai_key:
        return None

    from langchain_openai import ChatOpenAI

    if openrouter:
        return ChatOpenAI(
            model=model
            or os.environ.get("VERBATIM_LLM_MODEL")
            or "openai/gpt-4o-mini",
            temperature=temperature,
            api_key=openrouter,
            base_url=os.environ.get("OPENAI_BASE_URL")
            or "https://openrouter.ai/api/v1",
        )
    return ChatOpenAI(
        model=model or os.environ.get("VERBATIM_LLM_MODEL") or "gpt-4o-mini",
        temperature=temperature,
        api_key=openai_key,
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )


def _invoke_structured(schema: type, prompt: str) -> Any | None:
    """Try primary model, then a known JSON-schema-friendly OpenRouter fallback."""
    models: list[str | None] = [None]
    # If primary is an experimental free model, keep a reliable structured-output backup.
    primary_name = os.environ.get("VERBATIM_LLM_MODEL") or ""
    if _openrouter_api_key() and "gpt-4o-mini" not in primary_name:
        models.append(os.environ.get("VERBATIM_LLM_FALLBACK_MODEL") or "openai/gpt-4o-mini")

    last_error: Exception | None = None
    for model in models:
        llm = get_chat_model(temperature=0.0, model=model)
        if llm is None:
            continue
        try:
            structured = llm.with_structured_output(schema)
            return structured.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue
    if last_error:
        return None
    return None


def plan_query(question: str) -> QueryPlan:
    """Query Rewrite node: decompose any question into search queries + aspects."""
    if not llm_configured():
        from verbatim.citations import offline_plan_query

        return offline_plan_query(question)

    prompt = (
        "You plan retrieval for a grounded RAG system over mixed corpora "
        "(meeting transcripts with noisy ASR, policy docs, PDFs).\n"
        "Return 1–3 concise search queries that cover both formal wording and "
        "casual/conversational phrasing a speaker might actually say.\n\n"
        "required_aspects rules:\n"
        "- Extract ONLY concrete entities, attributes, or specific metrics the "
        "user is asking for (e.g. \"battery type\", \"casing material\", "
        "\"refund dollar limit\", \"follow-up owner\").\n"
        "- Do NOT put generic structural labels like \"action items\", \"summary\", "
        "\"takeaways\", \"usability complaints\", \"shortcomings\", \"complaints\", "
        "\"tasks\", \"preparation tasks\", or \"next steps\" into required_aspects — "
        "those describe the format of the answer, not a literal keyword that must "
        "appear verbatim in the source.\n"
        "- Use an empty list for open-ended synthesis / multi-speaker format asks.\n"
        "Do not invent domain keywords beyond what the question implies.\n\n"
        f"User question: {question}"
    )
    try:
        plan = _invoke_structured(QueryPlan, prompt)
        if isinstance(plan, QueryPlan) and plan.sub_queries:
            from verbatim.citations import filter_concrete_aspects

            # Always keep the original question as a retrieval anchor.
            queries = [question]
            for sub in plan.sub_queries:
                text = (sub or "").strip()
                if text and text.lower() not in {q.lower() for q in queries}:
                    queries.append(text)
                if len(queries) >= 3:
                    break
            return QueryPlan(
                sub_queries=queries[:3],
                required_aspects=filter_concrete_aspects(
                    [a.strip() for a in plan.required_aspects if a.strip()]
                ),
            )
    except Exception:
        pass
    from verbatim.citations import offline_plan_query

    return offline_plan_query(question)


def ground_answer(
    question: str,
    chunks: list[Chunk],
    required_aspects: list[str],
) -> GroundedDraft:
    """Grounded Answer node: synthesize + aspect-gate from retrieved chunks only."""
    if not llm_configured() or not chunks:
        from verbatim.citations import offline_ground_answer

        return offline_ground_answer(question, chunks, required_aspects)

    catalog_lines: list[str] = []
    allowed_ids: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        allowed_ids.append(chunk.chunk_id)
        catalog_lines.append(f"[{index}] chunk_id={chunk.chunk_id}\n{chunk.text}")
    catalog = "\n\n".join(catalog_lines)
    aspects = ", ".join(required_aspects) if required_aspects else "(none — open-ended)"

    prompt = (
        "You are a strict grounded QA assistant for Verbatim.\n"
        "Answer ONLY using the numbered retrieved context below.\n"
        "Context chunks are ordered by retrieval relevance ([1] = strongest).\n"
        "You MAY paraphrase noisy ASR into clean third-person Markdown, but every "
        "factual claim must be supported by a verbatim_quote copied from a chunk.\n"
        "Use inline [n] citations that match the numbered context (not chunk_id).\n"
        "supporting_quotes must use the real chunk_id strings from the context.\n\n"
        "Status rules:\n"
        "- answered: every concrete required aspect is present in the context "
        "(or, when required_aspects is empty, the question is answered by the "
        "underlying facts/commitments in the chunks).\n"
        "- insufficient_evidence: context is related but at least one concrete "
        "required aspect is missing — say what was found (with [n]) and what is "
        "missing.\n"
        "- not_in_sources: nothing relevant; empty markdown and quotes.\n"
        "Do NOT abstain only because wording differs from the question.\n\n"
        "When answering synthesis or multi-speaker questions (tasks, next steps, "
        "complaints, decisions, roles):\n"
        "- Look for concrete commitments, assignments, or issues raised by speakers "
        "(e.g. someone stating what they or another person will work on next), even "
        "if the transcript never uses formal labels like \"action items\" or "
        "\"usability complaints\".\n"
        "- Only return insufficient_evidence if the retrieved chunks lack those "
        "underlying facts or commitments altogether.\n\n"
        f"Question: {question}\n"
        f"Required aspects: {aspects}\n\n"
        f"Retrieved context:\n{catalog}"
    )
    try:
        draft = _invoke_structured(GroundedDraft, prompt)
        if isinstance(draft, GroundedDraft):
            return _sanitize_draft(draft, set(allowed_ids), chunks)
    except Exception:
        pass
    from verbatim.citations import offline_ground_answer

    return offline_ground_answer(question, chunks, required_aspects)


def _remap_markdown_citations(
    markdown: str,
    chunks: list[Chunk],
    kept: list[SupportingQuote],
) -> str:
    """Rewrite [n] markers from catalog indices to surviving quote/source indices.

    Catalog [n] refers to chunks[n-1] as shown to the LLM. After sanitization,
    UI sources are ordered by kept supporting_quotes, so markers must match that
    order. Dropped quotes have their [n] stripped.
    """
    if not markdown:
        return ""
    catalog = {index: chunk.chunk_id for index, chunk in enumerate(chunks, start=1)}
    new_index: dict[str, int] = {}
    for quote in kept:
        if quote.chunk_id not in new_index:
            new_index[quote.chunk_id] = len(new_index) + 1

    def replace(match: re.Match[str]) -> str:
        old = int(match.group(1))
        chunk_id = catalog.get(old)
        if chunk_id is None:
            return ""
        mapped = new_index.get(chunk_id)
        return f"[{mapped}]" if mapped is not None else ""

    remapped = re.sub(r"\[(\d+)\]", replace, markdown)
    # Clean spaces left by stripped markers: "word  ." / "word ,"
    remapped = re.sub(r" +([.,;:])", r"\1", remapped)
    remapped = re.sub(r" {2,}", " ", remapped)
    return remapped.strip()


def _sanitize_draft(
    draft: GroundedDraft,
    allowed_ids: set[str],
    chunks: list[Chunk],
) -> GroundedDraft:
    """Drop ungrounded quotes and reindex markdown [n] to surviving sources."""
    from verbatim.chunking import tokenize

    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    kept: list[SupportingQuote] = []
    for quote in draft.supporting_quotes:
        if quote.chunk_id not in allowed_ids:
            continue
        source = by_id.get(quote.chunk_id)
        if source is None:
            continue
        verbatim = (quote.verbatim_quote or "").strip()
        if not verbatim:
            continue
        # Prefer exact/near-exact spans; allow light whitespace drift.
        compact_source = " ".join(source.text.split()).lower()
        compact_quote = " ".join(verbatim.split()).lower()
        if compact_quote in compact_source:
            kept.append(quote.model_copy(update={"verbatim_quote": verbatim}))
            continue
        source_tokens = set(tokenize(source.text))
        claim_tokens = [
            token
            for token in tokenize(verbatim)
            if len(token) > 3 or any(character.isdigit() for character in token)
        ]
        if claim_tokens and all(token in source_tokens for token in claim_tokens):
            kept.append(quote.model_copy(update={"verbatim_quote": verbatim}))

    status = draft.status
    message = draft.message
    markdown = _remap_markdown_citations(draft.markdown_answer or "", chunks, kept)
    if status == "not_in_sources" or (not kept and status != "insufficient_evidence"):
        if not kept:
            status = "not_in_sources"
            message = message or "not in the sources"
            markdown = ""
    elif status == "answered" and not kept:
        status = "not_in_sources"
        message = "not in the sources"
        markdown = ""
    if status == "insufficient_evidence" and not message:
        message = "insufficient evidence"
    if status == "answered":
        message = ""
    return GroundedDraft(
        status=status,
        markdown_answer=markdown,
        supporting_quotes=kept,
        message=message,
    )
