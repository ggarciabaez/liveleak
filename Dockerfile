# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:latest AS uv
FROM python:3.12-slim-bookworm

ENV UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=120 \
    UV_CONCURRENT_DOWNLOADS=3 \
    PYTHONUNBUFFERED=1 \
    PATH="/backend/.venv/bin:$PATH" \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /bin/uv
WORKDIR /backend
COPY pyproject.toml uv.lock ./
ARG DEVICE=cpu
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra ${DEVICE} \
    && uv pip check

COPY backend/ backend/
COPY modules/ modules/
EXPOSE 5020
# Fetch any missing model files from the GitHub Release, then start the server.
CMD ["sh", "-c", "python -m backend.fetch_models && exec python -m backend.backend"]
