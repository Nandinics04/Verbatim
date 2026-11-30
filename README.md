# Verbatim

Cited RAG over a written policy and meetings. Every claim keeps a citation; missing evidence abstains.

A teammate asks: "Can we refund $400 on an enterprise R-14 ticket, and who owns the follow-up?" The wiki only says a refund over $200 needs a manager. The exception was spoken in a meeting. Verbatim returns both, names who owns the follow-up, and refuses a code that never appears.

Audio, a human transcript, and a downloaded meeting transcript all become the same chunks. Search does not see the microphone.

**Architecture (diagrams + worked example):** [DESIGN.md](DESIGN.md)

```mermaid
flowchart LR
  Q[Question] --> RW[Rewrite]
  RW --> F[Fuse]
  F --> RR[Rerank]
  RR --> GA[Ground]
  GA --> CK[Citation check]
  CK --> UI[Markdown + n pills]
```

## Scenario

Northwind Support, meeting `2026-03-12-refund-review`.

| When | Who | What |
| --- | --- | --- |
| 00:03:12 | Nandini | An enterprise ticket with code R-14 can be refunded up to $500 without a manager. |
| | Omar | Finance agrees with exception. |
| | Mark | Who owns the follow-up? |
| | Nandini | Sam is the owner of the follow-up. |

The wiki is `data/scenario/refund-policy.md`. The meeting is `data/scenario/meeting.json`. Records point at real turn ids. A record that cites a missing turn is rejected. The same meeting, read aloud, is `data/scenario/Recording.wav`.

## What works now

The walkthrough is `notebook/01_scenario.ipynb`. Numbers are in `notes/eval.md`. Design detail is in [DESIGN.md](DESIGN.md).

- Meeting turns, decisions, actions, and wiki sections become chunks. A turn chunk keeps the speaker and timestamp. Topic windows are context, not the primary search unit.
- LangGraph ask path: **Query Rewrite → Hybrid Fuse (BM25 + MiniLM + RRF) → Rerank (top 10, score-ordered) → Grounded Answer → Citation Check**. Trace pills in the UI match those five stages.
- With `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`), rewrite and ground use structured LLM I/O: synthesized Markdown with `[n]` markers and verbatim supporting quotes. Without a key, the same graph falls back to extractive grounding (`llm: offline` on `/api/health`).
- After grounding, `_sanitize_draft` drops quotes that are not in the cited chunk and **remaps** `[n]` markers so UI pills stay aligned with surviving sources.
- Citation check is deterministic: rejects invented chunk ids and numbers / long tokens that are not in the cited text.
- BM25 ranks turn, record, and section chunks. Embeddings use `sentence-transformers/all-MiniLM-L6-v2`; rerank uses `BAAI/bge-reranker-base`.
- faster-whisper turns `Recording.wav` into the same meeting shape. pyannote (or energy fallback) attaches speaker labels.
- AMI meeting annotations and one EnterpriseRAG-Bench Fireflies slice load as the same chunk type — rewrite/ground stay corpus-agnostic (no hard-coded roles or ticket codes).

On the ten Northwind questions, BM25 and fusion both reach recall@5 of 0.67 on the refund question. Fusion moves the first gold chunk from rank 3 to rank 2. The bare query `Z-99` still returns nothing.

## Run

Requires [uv](https://docs.astral.sh/uv/), Python 3.13, and Node.js for the UI.

```powershell
uv sync
```

### Environment

Create a gitignored `.env` at the repo root:

```env
OPENROUTER_API_KEY=sk-or-v1-...
VERBATIM_LLM_MODEL=openai/gpt-4o-mini
HF_TOKEN=hf_...
```

- Prefer a model that supports structured / JSON-schema output on OpenRouter. If a free vision model fails tool-calling, switch to `openai/gpt-4o-mini` or `google/gemini-2.0-flash-001`.
- Legacy alias `PRACTICE_ROOM_LLM_KEY` is still accepted as the OpenRouter key.
- Optional: `OPENAI_API_KEY` (native OpenAI), `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`.

Confirm the backend before UI testing:

```powershell
# after API is up
Invoke-RestMethod http://127.0.0.1:8000/api/health
# expect: llm "online", mode "hybrid" when torch loads
```

### Notebook

Open `notebook/01_scenario.ipynb` and choose the project kernel `.venv`. Run the cells from the top.

### Web UI

Terminal 1 — API (first start loads MiniLM and the reranker):

```powershell
uv run uvicorn verbatim.api:app --reload --port 8000
```

Terminal 2 — UI:

```powershell
cd web
npm install
npm run dev
```

Open http://localhost:5173 and sign in. Default accounts (created under `data/auth/`, gitignored):

| User | Password | Role | Access |
| --- | --- | --- | --- |
| `admin` | `admin123` | admin | ask, upload, speech, corpora |
| `verbatim` | `verbatim` | user | ask, upload, speech |
| `viewer` | `viewer123` | viewer | ask / browse only |

Override admin with `VERBATIM_USERNAME` / `VERBATIM_PASSWORD`, or set `VERBATIM_SECRET` for signing keys. Tokens expire in 12 hours and logout revokes them.

The Ask box is prefilled with the Northwind refund question. Left pane toggles sources; center pane shows **Rewrite → Fuse → Rerank → Answer → Citation Check**. Click a `[n]` pill to open the source on the right; PDF hits show page text with page navigation. Verbatim quotes sit in the collapsible drawer under the answer.

If Windows Application Control blocks `torch` DLLs, the API still serves answers with BM25 only. Hybrid retrieval and cross-encoder rerank turn on when sentence-transformers can load.

Speech needs extra setup. `HF_TOKEN` goes in `.env`. Accept the pyannote model pages for `speaker-diarization-3.1`, `segmentation-3.0`, and `speaker-diarization-community-1` on the same Hugging Face account. PyAV is pinned to 18.1.0 so faster-whisper can open the wav. Diarization is given the waveform in memory, because torchcodec needs FFmpeg's shared DLLs on Windows.

Transcription uses local **faster-whisper** (`tiny.en` by default via CTranslate2) and does **not** need torch. Override with `VERBATIM_WHISPER_MODEL=base` for higher quality. Hugging Face cloud ASR is only a fallback; optional `OPENAI_API_KEY` enables OpenAI Whisper as another fallback.

If Windows Application Control blocks `torch` (WinError 4551), search stays on BM25 and local **pyannote** cannot load. **Diarize audio** still runs via energy-based speech activity (or Whisper timestamps) and labels segments as `SPEAKER_00`, with a warning in the UI.

### AMI meeting annotations

`data/ami/` is gitignored. The notebook reads one meeting from the AMI manual annotations, not from the audio. The dataset is **AMI Corpus manual annotations v1.6.2** (CC BY 4.0), about 22 MB.

1. Download [ami_public_manual_1.6.2.zip](http://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip).
2. Unzip it so the word files are at `data/ami/ami_public_manual_1.6.2/words/`.
3. The notebook uses meeting `ES2004a` only: `ES2004a.A.words.xml` through `ES2004a.D.words.xml`, and the summary `data/ami/ami_public_manual_1.6.2/abstractive/ES2004a.abssumm.xml`.

Do not download the AMI headset recordings. The words and the abstractive summary are enough.

### EnterpriseRAG-Bench

Questions and documents come from Hugging Face dataset `onyx-dot-app/EnterpriseRAG-Bench` (MIT). The notebook loads the `questions` split, then streams the `documents` split and keeps the gold Fireflies document for `qst_0004` plus 200 other documents. The document file is about 1.3 GB and is cached by Hugging Face on first run. It does not load all 511,962 documents.

## Deploy (Docker)

One container serves the API and the built Vite UI from the same origin (`/api/*` + SPA). Files: `Dockerfile`, `.dockerignore`, `render.yaml` (Render), `railway.toml` (Railway).

### What to set in the host dashboard

| Variable | Required | Notes |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | for `llm: online` | Or `OPENAI_API_KEY` |
| `VERBATIM_LLM_MODEL` | recommended | e.g. `openai/gpt-4o-mini` |
| `VERBATIM_SECRET` | recommended | Signs auth tokens |
| `VERBATIM_PASSWORD` | optional | Overrides default `admin123` |
| `HF_TOKEN` | for pyannote speech | Not needed for Ask-only |
| `VERBATIM_SKIP_HYBRID` | plan-dependent | `true` on small Render; **`false` on Railway 4 GB** for hybrid |
| `VERBATIM_CORS_ORIGINS` | optional | Comma-separated extras if the UI is on another origin |

Hybrid MiniLM + reranker needs roughly **2–4 GB RAM** plus a volume on `/app/.cache` so models survive restarts.

### Railway (recommended for hybrid)

Keep Render as the BM25 demo if you like; deploy a **second** service here for hybrid.

1. Push latest code (including `railway.toml` + Dockerfile) to GitHub.
2. [Railway](https://railway.com) → **New Project** → **Deploy from GitHub** → `Nandinics04/Verbatim`.
3. Service settings:
   - Builder uses root `Dockerfile` (see `railway.toml`)
   - Memory / plan: aim for **~4 GB**
   - Health check: `/api/health` (timeout ≥ 300s — first hybrid boot downloads models)
4. **Variables:**

```text
OPENROUTER_API_KEY=<your-key>
VERBATIM_LLM_MODEL=openai/gpt-4o-mini
VERBATIM_SECRET=<long-random-string>
VERBATIM_PASSWORD=<your-admin-password>
VERBATIM_SKIP_HYBRID=false
VERBATIM_WEB_DIST=/app/web/dist
HF_HOME=/app/.cache/huggingface
TRANSFORMERS_CACHE=/app/.cache/huggingface
SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers
```

5. **Volume** → mount path `/app/.cache` (Hobby default 5 GB is enough).
6. **Generate domain** → open the URL → wait until `/api/health` shows `"mode":"hybrid"` (may stay `"hybrid_loading":true` for a few minutes).

CLI alternative (after `npx @railway/cli login`):

```powershell
npx @railway/cli init
npx @railway/cli up
npx @railway/cli variable set VERBATIM_SKIP_HYBRID=false
npx @railway/cli variable set OPENROUTER_API_KEY=...
npx @railway/cli domain
```

### Render (BM25-friendly demo)

1. Push `Dockerfile`, `.dockerignore`, and `render.yaml` to GitHub.
2. [Render](https://dashboard.render.com) → **New** → **Blueprint** or Docker Web Service → `Nandinics04/Verbatim`.
3. Set `VERBATIM_SKIP_HYBRID=true` on small plans so the service does not OOM.
4. Open `https://<service>.onrender.com`, confirm `/api/health` shows `llm: online`.

### Local production smoke test (no Docker)

```powershell
cd web; npm run build; cd ..
$env:VERBATIM_WEB_DIST = (Resolve-Path web\dist).Path
$env:VERBATIM_SKIP_HYBRID = "true"   # optional; omit for hybrid
uv run uvicorn verbatim.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 — same-origin UI + `/api/health`.

### Local Docker image

```powershell
docker build -t verbatim .
docker run --rm -p 8000:8000 `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -e VERBATIM_LLM_MODEL=openai/gpt-4o-mini `
  -e VERBATIM_SKIP_HYBRID=true `
  verbatim
```

First hybrid boot (without skip) downloads MiniLM/reranker into the cache volume and can take several minutes. If `docker build` fails with `HTTP response to HTTPS client` against `registry-1.docker.io`, fix Docker Desktop → **Docker Engine** registry mirrors / proxy (or build on Render instead).

## Layout

```text
DESIGN.md          five-stage ask path, diagrams, worked example
Dockerfile         multi-stage: Vite build + uv Python runtime
railway.toml       Railway Docker + healthcheck (hybrid host)
render.yaml        Render Blueprint (BM25-friendly demo)
data/scenario/     wiki, hand-written meeting, and Recording.wav
data/ami/          AMI annotations, gitignored
data/uploads/      PDF uploads and EnterpriseRAG cache, gitignored
notebook/          step-by-step walkthrough
notes/eval.md      recall, abstention, AMI, and the Redwood slice
src/verbatim/      search package + FastAPI (graph, llm, citations, search)
web/               React UI (Vite); production build served from web/dist
pyproject.toml     dependencies managed by uv
.env               secrets, not committed
```

## Limits

The API citation check allows only reranked (or post-answer ordered) chunk ids. Abstention still fails when an unanswerable question shares ordinary words with the sources and the offline extractive path stitches a weak hit. A long transcript can fill the top ranks with its own sections. PDF page rendering is extractive text in the source viewer, not a full PDF canvas. Structured-output quality depends on the OpenRouter model; fall back to a JSON-schema-capable chat model if grounding fails open.
