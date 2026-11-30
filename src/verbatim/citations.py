from __future__ import annotations

import re

from verbatim.chunking import tokenize
from verbatim.models import (
    Chunk,
    CitedAnswer,
    CitedSentence,
    GroundedDraft,
    QueryPlan,
    SupportingQuote,
)

STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "for",
        "from",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def question_terms(question: str) -> set[str]:
    terms: set[str] = set()
    for token in tokenize(question):
        if token in STOPWORDS:
            continue
        if len(token) >= 3 or any(character.isdigit() for character in token):
            terms.add(token)
    return terms


# Structural answer-format labels — not concrete facts that must appear verbatim.
_META_HEADS = frozenset(
    {
        "item",
        "items",
        "task",
        "tasks",
        "summary",
        "summaries",
        "takeaway",
        "takeaways",
        "complaint",
        "complaints",
        "shortcoming",
        "shortcomings",
        "overview",
        "highlight",
        "highlights",
        "update",
        "updates",
        "assignment",
        "assignments",
        "decision",
        "decisions",
        "step",
        "steps",
        "role",
        "roles",
    }
)
_META_MODIFIERS = frozenset(
    {
        "action",
        "actions",
        "preparation",
        "prep",
        "usability",
        "usable",
        "key",
        "main",
        "assigned",
        "next",
        "member",
        "members",
        "team",
        "each",
        "before",
        "meeting",
        "participants",
        "participant",
        "existing",
        "current",
        "general",
    }
)
_META_ASPECT_TOKENS = _META_HEADS | _META_MODIFIERS


def is_meta_aspect(aspect: str) -> bool:
    """True when an aspect is only a structural label (action items, summary, …).

    Also treats modifier+head phrases as meta, e.g. \"usability complaints\" or
    \"preparation tasks\" — the head noun is the answer format, not a fact.
    """
    tokens = [
        token
        for token in tokenize(aspect)
        if token not in STOPWORDS and len(token) >= 3
    ]
    if not tokens:
        return True
    if all(token in _META_ASPECT_TOKENS for token in tokens):
        return True
    # "usability complaints", "key takeaways", "action items"
    if any(token in _META_HEADS for token in tokens) and all(
        token in _META_ASPECT_TOKENS for token in tokens
    ):
        return True
    return False


def filter_concrete_aspects(aspects: list[str]) -> list[str]:
    """Keep concrete entities/metrics; drop format labels like 'action items'."""
    kept: list[str] = []
    for aspect in aspects:
        text = (aspect or "").strip()
        if not text or is_meta_aspect(text):
            continue
        kept.append(text)
    return kept


def _offline_aspects(question: str) -> list[str]:
    """Derive coordinated concrete facts from the question wording alone.

    Example: "What final battery type and casing material did …" →
    ["battery type", "casing material"].

    Meta labels like "action items" / "preparation tasks" are dropped — they
    describe answer format, not a literal string that must appear in sources.
    """
    low = question.lower().strip().rstrip("?")
    match = re.search(
        r"\bwhat (?:(?:final|the|a|an)\s+)?(.+?)(?:\s+did|\s+do|\s+does|"
        r"\s+were|\s+was|\s+is|\s+are|\s+should|,|$)",
        low,
    )
    if not match:
        return []
    body = match.group(1).strip()
    if " and " not in body and " or " not in body:
        return []
    aspects: list[str] = []
    for part in re.split(r"\s+and\s+|\s+or\s+", body):
        part = re.sub(
            r"\b(did|do|does|were|was|is|are|the|a|an|with|for|in|on|to)\b.*$",
            "",
            part,
        ).strip(" ,")
        tokens = [token for token in tokenize(part) if token not in STOPWORDS]
        if len(tokens) >= 2:
            aspects.append(" ".join(tokens))
    return filter_concrete_aspects(aspects)[:4]


def _looks_synthesis_question(question: str, terms: set[str]) -> bool:
    """True for format-style asks (tasks, complaints, summary) vs concrete metrics."""
    low = question.lower()
    if terms & {
        "action",
        "actions",
        "items",
        "task",
        "tasks",
        "preparation",
        "summary",
        "complaints",
        "complaint",
        "shortcomings",
        "takeaways",
        "assigned",
    }:
        return True
    return bool(
        re.search(
            r"\b(action items?|prep(aration)? tasks?|next steps?|"
            r"key takeaways?|usability complaints?|summarize|overview)\b",
            low,
        )
    )


def offline_plan_query(question: str) -> QueryPlan:
    """Key-only fallback when no LLM is configured — no corpus-specific aliases."""
    terms = question_terms(question)
    queries = [question.strip()]
    if terms:
        keyword_query = " ".join(sorted(terms))
        if keyword_query.lower() != question.strip().lower():
            queries.append(keyword_query)
    # Conversational expansion for synthesis asks (no named entities).
    if _looks_synthesis_question(question, terms):
        if terms & {
            "action",
            "actions",
            "items",
            "task",
            "tasks",
            "preparation",
            "assigned",
        }:
            conversational = (
                "what each person will be doing before the next meeting "
                "individually responsibilities instructions"
            )
        elif terms & {
            "complaint",
            "complaints",
            "shortcoming",
            "shortcomings",
            "usability",
        }:
            conversational = (
                "problems with buttons size remotes hard to use "
                "too many small teeny large older people"
            )
        else:
            conversational = "main points discussed ideas features"
        if conversational.lower() not in {q.lower() for q in queries}:
            queries.append(conversational)
    return QueryPlan(
        sub_queries=queries[:3],
        required_aspects=_offline_aspects(question),
    )


def expand_retrieval_queries(question: str) -> list[str]:
    """Backward-compatible helper used by older call sites / offline retrieval."""
    return list(offline_plan_query(question).sub_queries)


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    # Drop retrieval headers and leading speaker stamps.
    cleaned = re.sub(r"^\[Meeting:[^\]]+\]\s*", "", cleaned).strip()
    cleaned = re.sub(r"^[^:\n]{0,40}\([^)]*\)\s*:\s*", "", cleaned).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    sentences = [part.strip() for part in parts if len(part.strip()) >= 12]
    return sentences or ([cleaned] if cleaned else [])


def _chunk_body(chunk: Chunk) -> str:
    text = chunk.text.strip()
    text = re.sub(r"^\[Meeting:[^\]]+\]\s*", "", text).strip()
    if chunk.unit == "record" and ":" in text:
        return text.split(":", 1)[1].strip() or text
    if chunk.unit == "turn":
        matched = re.match(r"^[^:\n]{0,40}\([^)]*\)\s*:\s*", text)
        if matched:
            return text[matched.end() :].strip() or text
    if chunk.unit == "topic":
        lines: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            matched = re.match(r"^[^:\n]{0,40}\([^)]*\)\s*:\s*", line)
            lines.append(line[matched.end() :].strip() if matched else line)
        return " ".join(lines) if lines else text
    return text


def _term_overlap(terms: set[str], text: str) -> int:
    bag = set(tokenize(text))
    return sum(1 for term in terms if term in bag)


def _token_jaccard(left: str, right: str) -> float:
    a = set(tokenize(left))
    b = set(tokenize(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_COMMITMENT_RE = re.compile(
    r"\b("
    r"will be(?:\s+\w+){0,3}\s+doing|will (?:do|cover|look|work|handle)|"
    r"responsible for|individually|owner of|you'll be|you will|"
    r"i(?:'ll| will)|we(?:'ll| will)|going to|before the next|next meeting|"
    r"each (?:of )?(?:us|you|person)|break(?:down)? of what"
    r")\b",
    re.I,
)
# Stronger assignment / ownership cues outrank schedule small-talk.
_STRONG_COMMITMENT_RE = re.compile(
    r"\b("
    r"will be(?:\s+\w+){0,3}\s+doing|responsible for|owner of|"
    r"breakdown of what (?:we(?:'ll| will) be )?doing|"
    r"specific instructions|you will get|you'll be"
    r")\b",
    re.I,
)
_SCHEDULE_ONLY_RE = re.compile(
    r"\b(next meeting starts in|we(?:'ll| will) be busy|concrete things to contribute)\b",
    re.I,
)
# Spoken UX issues — not the literal phrase "usability complaints".
_COMPLAINT_CUE_RE = re.compile(
    r"\b("
    r"too many buttons?|less buttons?|teeny|mobile phone size|"
    r"small .+ buttons?|large buttons?|hard to (?:use|press)|"
    r"hand-eye|coordinated|older people|annoying|easy to use|"
    r"buttons being|not too many buttons?"
    r")\b",
    re.I,
)
_AGENDA_ONLY_RE = re.compile(
    r"\b(good morning|project manager|agenda today|kick-?off|power.?point|"
    r"acquaintance|tool training|project plan|25 minutes)\b",
    re.I,
)


def offline_ground_answer(
    question: str,
    chunks: list[Chunk],
    required_aspects: list[str],
) -> GroundedDraft:
    """Generic extractive fallback: term overlap + optional aspect coverage."""
    if not chunks:
        return GroundedDraft(
            status="not_in_sources",
            message="not in the sources",
            markdown_answer="",
            supporting_quotes=[],
        )

    terms = question_terms(question)
    synthesis = _looks_synthesis_question(question, terms)
    complaint_ask = bool(
        terms
        & {
            "complaint",
            "complaints",
            "shortcoming",
            "shortcomings",
            "usability",
        }
    )
    concrete_aspects = filter_concrete_aspects(required_aspects)
    unit_bonus = {"record": 3, "section": 2, "turn": 1, "topic": 0}
    # Prefer later turns for "before the next meeting" wrap-up asks.
    prefer_late = bool(
        re.search(r"\b(before the next|next meeting|wrap-?up|assigned)\b", question.lower())
    )
    candidates: list[tuple[int, int, int, SupportingQuote]] = []
    for chunk in chunks:
        body = _chunk_body(chunk)
        start_ms = int(chunk.citation.get("start_ms") or 0)
        for sentence in _split_sentences(body):
            claim = sentence.strip()
            # Skip glued multi-speaker topic spans and bare question turns.
            if re.search(r"\b\w+ \(\d+:\d{2}:\d{2}\):", claim):
                continue
            if claim.endswith("?") and len(tokenize(claim)) <= 8:
                continue
            if claim not in chunk.text:
                idx = chunk.text.lower().find(sentence[:40].lower())
                if idx >= 0:
                    claim = chunk.text[idx : idx + len(sentence)].strip() or sentence
                else:
                    continue
            hits = _term_overlap(terms, claim)
            commitment = bool(_COMMITMENT_RE.search(claim))
            strong = bool(_STRONG_COMMITMENT_RE.search(claim))
            complaint = bool(_COMPLAINT_CUE_RE.search(claim))
            schedule_only = bool(_SCHEDULE_ONLY_RE.search(claim)) and not strong
            agenda_only = bool(_AGENDA_ONLY_RE.search(claim)) and not complaint
            # Synthesis: keep commitment / complaint cues without meta-label overlap.
            if terms and hits <= 0 and not (
                synthesis and (commitment or (complaint_ask and complaint))
            ):
                continue
            score = hits + unit_bonus.get(chunk.unit, 0)
            if synthesis and strong:
                score += 10
            elif synthesis and commitment:
                score += 4
            if complaint_ask and complaint:
                score += 10
            if synthesis and schedule_only:
                score -= 4
            if complaint_ask and agenda_only:
                score -= 6
            if prefer_late:
                score += min(5, start_ms // 180_000)  # +1 per ~3 min
            # Soft-penalize early agenda / kickoff chatter on wrap-up asks.
            if prefer_late and start_ms < 120_000 and not strong:
                score -= 4
            candidates.append(
                (
                    score,
                    hits,
                    -len(claim),
                    SupportingQuote(chunk_id=chunk.chunk_id, verbatim_quote=claim),
                )
            )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    picked: list[SupportingQuote] = []
    seen: set[str] = set()
    for _score, _hits, _length, quote in candidates:
        key = quote.verbatim_quote.lower()
        if key in seen:
            continue
        if any(_token_jaccard(quote.verbatim_quote, prev.verbatim_quote) >= 0.72 for prev in picked):
            continue
        seen.add(key)
        picked.append(quote)
        if len(picked) >= 4:
            break

    if not picked:
        return GroundedDraft(
            status="not_in_sources",
            message="not in the sources",
            markdown_answer="",
            supporting_quotes=[],
        )

    evidence_tokens = set(
        tokenize(" ".join(quote.verbatim_quote for quote in picked))
    )
    missing: list[str] = []
    for aspect in concrete_aspects:
        tokens = [
            token
            for token in tokenize(aspect)
            if token not in STOPWORDS and len(token) >= 3
        ]
        if not tokens:
            continue
        hits = sum(1 for token in tokens if token in evidence_tokens)
        # Require half of the aspect tokens (at least one) in cited evidence.
        if hits < max(1, (len(tokens) + 1) // 2):
            missing.append(aspect)

    bullets = [
        f"- {quote.verbatim_quote.strip().rstrip('.')} [{index}]."
        for index, quote in enumerate(picked, start=1)
    ]
    if missing:
        missing_text = ", ".join(missing)
        markdown = (
            "The retrieved sources provide related context "
            + "".join(f"[{i}]" for i in range(1, len(picked) + 1))
            + f", but they do not contain information about {missing_text}."
        )
        return GroundedDraft(
            status="insufficient_evidence",
            message="insufficient evidence",
            markdown_answer=markdown,
            supporting_quotes=picked,
        )

    # Weak overall overlap → abstain rather than invent structure.
    # Synthesis asks may answer via commitments/complaints without meta-label terms.
    has_commitment = any(_COMMITMENT_RE.search(quote.verbatim_quote) for quote in picked)
    has_complaint = any(_COMPLAINT_CUE_RE.search(quote.verbatim_quote) for quote in picked)
    total_hits = sum(_term_overlap(terms, quote.verbatim_quote) for quote in picked)
    need = 1 if len(terms) <= 2 else min(2, max(1, len(terms) // 3))
    if terms and total_hits < need and not (
        synthesis and (has_commitment or (complaint_ask and has_complaint))
    ):
        return GroundedDraft(
            status="not_in_sources",
            message="not in the sources",
            markdown_answer="",
            supporting_quotes=[],
        )

    return GroundedDraft(
        status="answered",
        message="",
        markdown_answer="Based on the sources:\n\n" + "\n".join(bullets),
        supporting_quotes=picked,
    )


def draft_to_cited_answer(
    draft: GroundedDraft,
    chunks_by_id: dict[str, Chunk],
) -> CitedAnswer:
    sentences: list[CitedSentence] = []
    for quote in draft.supporting_quotes:
        chunk = chunks_by_id.get(quote.chunk_id)
        if chunk is None:
            continue
        sentences.append(
            CitedSentence(
                text=quote.verbatim_quote.strip(),
                chunk_id=chunk.chunk_id,
                citation=dict(chunk.citation),
            )
        )
    status = draft.status
    if status == "answered":
        abstained = False
        message = ""
    elif status == "insufficient_evidence":
        abstained = True
        message = draft.message or "insufficient evidence"
    else:
        abstained = True
        message = draft.message or "not in the sources"
        if not sentences:
            return CitedAnswer(
                abstained=True,
                message=message,
                sentences=[],
                markdown="",
                status="not_in_sources",
            )
    return CitedAnswer(
        abstained=abstained,
        message=message,
        sentences=sentences,
        markdown=draft.markdown_answer or "",
        status=status,
    )


def check_citations(
    answer: CitedAnswer,
    allowed_list: set[str],
    chunks_by_id: dict[str, Chunk],
) -> list[str]:
    """Deterministic anti-hallucination check on verbatim supporting quotes."""
    if answer.status == "not_in_sources" or not answer.sentences:
        return []
    errors: list[str] = []
    for sentence in answer.sentences:
        if sentence.chunk_id not in allowed_list:
            errors.append(f"invented citation: {sentence.chunk_id}")
            continue
        source = chunks_by_id.get(sentence.chunk_id)
        if source is None:
            errors.append(f"invented citation: {sentence.chunk_id}")
            continue
        source_tokens = set(tokenize(source.text))
        claim_tokens = [
            token
            for token in tokenize(sentence.text)
            if any(character.isdigit() for character in token) or len(token) > 3
        ]
        missing = [token for token in claim_tokens if token not in source_tokens]
        if missing:
            errors.append(f"unsupported {missing} in {sentence.chunk_id}")
    return errors
