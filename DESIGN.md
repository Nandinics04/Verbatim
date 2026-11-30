# Verbatim design

Cited RAG over meetings, policy docs, and uploaded PDFs. Every claim in the answer must point at a retrieved chunk; invented ids and ungrounded numbers are rejected.

Architecture walkthrough with diagrams and a worked example. For setup and run commands, see [README.md](README.md).

---

## End-to-end flow

```mermaid
flowchart LR
  subgraph ingest [Ingest — same chunk shape]
    A[Meeting JSON / WAV] --> C[Chunks]
    B[Wiki / PDF] --> C
  end

  C --> I[(BM25 + MiniLM index)]

  Q[User question] --> G[LangGraph ask path]
  I --> G
  G --> UI[UI: Markdown + n pills + quote drawer]
```

Audio, a hand-written transcript, and a downloaded meeting all become the same `Chunk` records. Search never sees the microphone — only text chunks with citation metadata (speaker, timestamp, section path, page).

---

## Five-stage ask path

The UI trace and LangGraph together form five logical stages. Graph nodes are `rewrite → retrieve → answer → verify`; fuse and rerank are steps inside `retrieve`.

```mermaid
flowchart TB
  Q["Question"] --> R1

  subgraph R1 [1 · Query Rewrite]
    R1a["plan_query → QueryPlan"]
    R1b["sub_queries 1–3"]
    R1c["required_aspects optional"]
    R1a --> R1b
    R1a --> R1c
  end

  R1 --> R2

  subgraph R2 [2 · Hybrid Retrieval / Fuse]
    R2a["BM25 per sub-query"]
    R2b["Vector search per sub-query"]
    R2c["Reciprocal Rank Fusion"]
    R2a --> R2c
    R2b --> R2c
  end

  R2 --> R3

  subgraph R3 [3 · Rerank]
    R3a["bge-reranker-base"]
    R3b["Keep top 10 · score-ordered"]
    R3a --> R3b
  end

  R3 --> R4

  subgraph R4 [4 · Grounded Answer]
    R4a["ground_answer → GroundedDraft"]
    R4b["markdown with n markers"]
    R4c["supporting_quotes verbatim"]
    R4d["_sanitize_draft + remap n"]
    R4a --> R4b
    R4a --> R4c
    R4b --> R4d
    R4c --> R4d
  end

  R4 --> R5

  subgraph R5 [5 · Citation Check]
    R5a["chunk id must be in chosen set"]
    R5b["numbers / long tokens must appear in cited text"]
  end

  R5 --> OUT["CitedAnswer + sources for UI"]
```

| Stage | Code | Online (LLM key set) | Offline fallback |
| --- | --- | --- | --- |
| Query Rewrite | `llm.plan_query` | Structured `QueryPlan` via OpenRouter/OpenAI | Keyword expansion in `citations.offline_plan_query` |
| Fuse | `graph` retrieve | BM25 + MiniLM → RRF | BM25 only |
| Rerank | `search.rerank` | Cross-encoder, top-10 by score | Score-sort fused BM25 hits |
| Grounded Answer | `llm.ground_answer` | Synthesized Markdown + quotes | Extractive stitch from chunks |
| Citation Check | `citations.check_citations` | Deterministic (no LLM) | Same |

`/api/health` reports `llm: online` when `OPENROUTER_API_KEY` (or `OPENAI_API_KEY` / `PRACTICE_ROOM_LLM_KEY`) is set.

---

## Why citation remapping exists

The LLM sees evidence as catalog indices `[1]…[k]` matching the score-ordered chunk list. Sanitization may drop a quote that fails the verbatim substring check. Without remapping, later markers would point at the wrong source card.

```mermaid
flowchart LR
  subgraph before [After LLM draft]
    M1["markdown: … 1 … 2 … 3 … 4"]
    Q1["quotes: q1, q2, q3, q4"]
  end

  subgraph sanitize [_sanitize_draft]
    D["Drop q2 — not a substring of its chunk"]
    MAP["Remap: 1→1, 3→2, 4→3 · strip 2"]
  end

  subgraph after [UI-safe output]
    M2["markdown: … 1 … 2 … 3"]
    Q2["quotes / sources: q1, q3, q4"]
  end

  before --> sanitize --> after
```

**Example**

| Catalog index | Chunk | Quote kept? | UI index after sanitize |
| --- | --- | --- | --- |
| `[1]` | Rose: project manager | yes | `[1]` |
| `[2]` | paraphrased / not in chunk | **no** | stripped |
| `[3]` | Sam owns follow-up | yes | `[2]` |
| `[4]` | Finance agrees | yes | `[3]` |

Markdown before: `Rose is PM [1]. Sam owns follow-up [3][4].`  
Markdown after: `Rose is PM [1]. Sam owns follow-up [2][3].`

---

## Worked example: refund + owner

**Question:** *Can we refund $400 on an enterprise R-14 ticket, and who owns the follow-up?*

```mermaid
sequenceDiagram
  participant U as User
  participant RW as Rewrite
  participant F as Fuse
  participant RR as Rerank
  participant GA as Ground
  participant CK as Check
  participant UI as UI

  U->>RW: refund $400 enterprise R-14 + owner?
  RW->>RW: sub_queries + aspects<br/>limit, exception, owner
  RW->>F: 3 queries
  F->>F: BM25 ∥ MiniLM → RRF
  F->>RR: fused ids
  RR->>RR: top-10 score-ordered as 1…10
  RR->>GA: chunks + aspects
  GA->>GA: Markdown + quotes · sanitize/remap
  GA->>CK: CitedAnswer
  CK->>CK: ids + token checks
  CK->>UI: answer · sources · trace
```

**Typical grounded Markdown (shape):**

```markdown
Enterprise R-14 refunds may go up to $500 without a manager [1][2].
Sam owns the follow-up [3].
```

**Supporting quotes (drawer):** verbatim spans from those chunks only — never paraphrased claims.

**Statuses**

| Status | Meaning | UI |
| --- | --- | --- |
| `answered` | Aspects covered (or open-ended question grounded) | Full Markdown + pills |
| `insufficient_evidence` | Some context, not enough for every aspect | Partial answer + message |
| `not_in_sources` | Nothing usable | Abstain |

**Negative test:** *Does the battery or casing have defects?* → often `insufficient_evidence` / abstain when the corpus discusses batteries but never defects.

---

## Data model (ask path)

```mermaid
classDiagram
  class QueryPlan {
    sub_queries: str[1..3]
    required_aspects: str[]
  }
  class Chunk {
    chunk_id
    text
    unit: turn|topic|record|section
    citation: dict
  }
  class SupportingQuote {
    chunk_id
    verbatim_quote
  }
  class GroundedDraft {
    status
    markdown_answer
    supporting_quotes
    message
  }
  class CitedAnswer {
    abstained
    status
    markdown
    sentences: CitedSentence[]
  }
  QueryPlan --> Chunk : retrieve/rerank
  Chunk --> GroundedDraft : ground_answer
  GroundedDraft --> CitedAnswer : draft_to_cited_answer
```

Corpus-agnostic rule: rewrite and ground nodes do not hardcode AMI roles, Northwind ticket codes, or product names. Domain terms come only from the question and the retrieved chunks.

---

## Ingest paths

```mermaid
flowchart TB
  subgraph meetings [Meetings]
    MJ[meeting.json] --> CH
    WAV[Recording.wav] --> ASR[faster-whisper]
    ASR --> DIA[pyannote / energy fallback]
    DIA --> CH
    AMI[AMI word XMLs] --> CH
  end

  subgraph docs [Documents]
    MD[refund-policy.md] --> CH
    PDF[PDF upload] --> CH
    ENT[EnterpriseRAG slice] --> CH
  end

  CH[chunking → Chunk] --> IDX[BM25 index]
  CH --> EMB[MiniLM vectors]
```

- **Turn** chunks: searchable unit (speaker + timestamp).
- **Topic** windows: overlapping context; not the primary hit unit.
- **Record** chunks: decision / action / problem, only when numbers and long tokens appear in the cited turns.
- **Section** chunks: wiki / PDF sections.

---

## UI mapping

```mermaid
flowchart LR
  subgraph center [Center pane]
    T[Trace: Rewrite → Fuse → Rerank → Answer → Check]
    A[Answer Markdown with n pills]
    D[Collapsible quote drawer]
  end

  subgraph right [Source viewer]
    S[Highlighted chunk]
    P[PDF page text when applicable]
  end

  A -->|click n| S
  D --> S
```

Pill `[n]` indexes the **post-sanitize** source list (same order as surviving supporting quotes), not the pre-sanitize catalog.

---

## Package map

| Path | Role |
| --- | --- |
| `src/verbatim/graph.py` | LangGraph: rewrite → retrieve → answer → verify |
| `src/verbatim/llm.py` | OpenRouter/OpenAI structured I/O, sanitize + cite remap |
| `src/verbatim/citations.py` | Offline plan/ground, quote ranking, `check_citations` |
| `src/verbatim/search.py` | BM25, vectors, RRF, rerank |
| `src/verbatim/chunking.py` | Meeting / doc → chunks |
| `src/verbatim/engine.py` | Index lifecycle, `ask`, `/api/health` fields |
| `src/verbatim/api.py` | FastAPI |
| `web/` | React UI |

---

## Design constraints

1. **Verbatim quotes** — supporting text must be a substring (modulo whitespace) of the cited chunk, or pass the token-coverage fallback; otherwise the quote is dropped and markers remapped.
2. **Score-ordered catalog** — the LLM always sees `[1]` as the strongest cross-encoder hit among the top 10.
3. **Deterministic verify** — citation check never calls the LLM; it only validates ids and grounded tokens.
4. **Offline path** — without an API key the same graph runs with extractive grounding so demos still work (`llm: offline`).

## Deploy shape

```mermaid
flowchart LR
  GH[GitHub repo] --> R[Render Docker build]
  R --> C[Single web service]
  C --> API["/api/* FastAPI"]
  C --> SPA["/* Vite dist"]
  C --> CACHE[("/app/.cache HF models")]
```

One container, one origin. Blueprint: `render.yaml`. Env and RAM notes: [README.md](README.md#deploy-render--docker).
