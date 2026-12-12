# TODO(T16): single image, three entrypoints (api / ui / mcp). Run as non-root.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY . .
RUN useradd -m app && mkdir -p /app/.data && chown -R app /app
USER app
