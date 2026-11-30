from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Turn(BaseModel):
    turn_id: str
    speaker: str
    start_ms: int
    end_ms: int
    text: str


class Record(BaseModel):
    kind: Literal["decision", "problem", "action"]
    text: str
    owner: str
    turn_ids: list[str] = Field(min_length=1)


class Meeting(BaseModel):
    meeting_id: str
    turns: list[Turn]
    records: list[Record] = Field(default_factory=list)

    @model_validator(mode="after")
    def records_point_at_real_turns(self):
        known = {turn.turn_id for turn in self.turns}
        for record in self.records:
            unknown = [turn_id for turn_id in record.turn_ids if turn_id not in known]
            if unknown:
                raise ValueError(f"Unknown turn_ids: {unknown}")
        return self


class Document(BaseModel):
    doc_id: str
    source_type: str
    title: str
    text: str
    section_path: str


class Chunk(BaseModel):
    chunk_id: str
    text: str
    source_type: str
    unit: Literal["turn", "topic", "record", "section"]
    citation: dict


class CitedSentence(BaseModel):
    text: str
    chunk_id: str
    citation: dict


AnswerStatus = Literal["answered", "insufficient_evidence", "not_in_sources"]


class CitedAnswer(BaseModel):
    abstained: bool
    message: str
    sentences: list[CitedSentence]
    # Cohesive Markdown answer with inline [n] markers; sentences stay for verification.
    markdown: str = ""
    # answered | insufficient_evidence (partial context) | not_in_sources
    status: AnswerStatus = "answered"


class QueryPlan(BaseModel):
    """Corpus-agnostic retrieval plan from the Query Rewrite node."""

    sub_queries: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1–3 search queries mixing formal and conversational phrasing",
    )
    required_aspects: list[str] = Field(
        default_factory=list,
        description="Atomic facts the answer must cover (empty if open-ended)",
    )


class SupportingQuote(BaseModel):
    chunk_id: str
    verbatim_quote: str


class GroundedDraft(BaseModel):
    """Structured output from the Grounded Answer node."""

    status: AnswerStatus
    markdown_answer: str = ""
    supporting_quotes: list[SupportingQuote] = Field(default_factory=list)
    message: str = ""
