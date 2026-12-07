# syntax=docker/dockerfile:1
# Multi-stage build: wheels are built once, the runtime image carries no
# compilers. EXTRAS controls optional heavy backends (docling/embeddings/rerank).
FROM python:3.12-slim AS builder

ARG EXTRAS="docling,embeddings,rerank"
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --upgrade pip setuptools wheel \
    && if [ -n "$EXTRAS" ]; then \
         python -m pip wheel --wheel-dir /wheels ".[${EXTRAS}]"; \
       else \
         python -m pip wheel --wheel-dir /wheels .; \
       fi


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app
COPY --from=builder /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels fin-doc-intel \
    && rm -rf /wheels

COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser src ./src
RUN mkdir -p data artifacts && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
