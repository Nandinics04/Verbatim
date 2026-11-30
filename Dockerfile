# syntax=docker/dockerfile:1

# --- Frontend ---
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY web/ ./
RUN npm run build

# --- Backend runtime ---
FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers \
    PORT=8000 \
    VERBATIM_WEB_DIST=/app/web/dist \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false

# ffmpeg/libsndfile: faster-whisper + av; libgomp: torch CPU
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        ffmpeg \
        libgomp1 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv

WORKDIR /app

# Install Python deps before copying source so layer cache stays warm.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data/scenario ./data/scenario

# Lockfile may resolve CUDA torch; reinstall CPU wheels for smaller RAM footprint.
RUN uv sync --frozen --no-dev \
    && uv pip install --python .venv/bin/python \
        --index-url https://download.pytorch.org/whl/cpu \
        --reinstall \
        torch \
    && mkdir -p /app/data/auth /app/data/uploads /app/.cache

COPY --from=web /web/dist /app/web/dist

# Optional: warm MiniLM + reranker at build (slow, larger image). Skip by default
# so first cold start downloads them into HF_HOME (use a persistent disk on Render).
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

# Render injects PORT; bind 0.0.0.0 so the platform port scan succeeds.
# Hybrid models load in a background thread after startup (see SearchEngine).
CMD ["sh", "-c", "exec uv run uvicorn verbatim.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
