# syntax=docker/dockerfile:1.7
# CB-Assist: single slim Python 3.12 image serving api, ui, and mcp entrypoints as non-root.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app


WORKDIR /app

# Install dependencies first to maximize BuildKit layer + pip cache reuse.
COPY pyproject.toml ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-build-isolation -e . || pip install -e .

# Copy remaining runtime entrypoints (secrets and local artifacts excluded by .dockerignore).
COPY .streamlit ./.streamlit
COPY ui ./ui
COPY mcp_server ./mcp_server
COPY scripts ./scripts

RUN groupadd --system app \
    && useradd --system --gid app --create-home app \
    && mkdir -p /app/.data \
    && chown -R app:app /app

USER app
