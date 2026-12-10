FROM ghcr.io/astral-sh/uv:0.13.7 AS uv
FROM python:3.11-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app LOCAL_PROGRESS_DIRECTORY=/app/artifacts/progress
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/app ./app
COPY backend/alembic.ini ./
COPY scripts ./scripts
COPY data ./data
RUN python scripts/ingest.py --check \
    && python scripts/corpus_db.py prepare-model \
    && python scripts/prepare_groq_tokenizer.py \
    && useradd --create-home appuser \
    && mkdir -p artifacts/progress artifacts/openai-sessions \
    && chown -R appuser:appuser artifacts
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1
USER appuser
CMD ["sh", "-ec", "alembic upgrade head && python scripts/corpus_db.py ingest && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
