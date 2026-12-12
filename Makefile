# Use the project venv automatically when it exists, so no manual `source .venv/bin/activate`.
BIN := $(if $(wildcard .venv/bin),.venv/bin/,)

.PHONY: install smoke ingest mcp api ui test lint check eval up down graph
install:   ## create venv + install deps
	python3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -e ".[dev]"
smoke:     ## verify Gemini / Pinecone / LangSmith connectivity
	$(BIN)python scripts/smoke_test.py
ingest:    ## index sample documents into Pinecone
	python scripts/ingest.py --recreate
mcp:       ## run enterprise MCP server on :8001
	python -m mcp_server.server
api:       ## run FastAPI on :8000
	uvicorn cb_assistant.api.main:app --reload --port 8000
ui:        ## run Streamlit on :8501
	streamlit run ui/app.py
test:
	$(BIN)pytest -q
lint:
	$(BIN)ruff check . && $(BIN)ruff format --check . && $(BIN)mypy src
check:     ## lint + tests (run before every commit)
	$(MAKE) lint
	$(MAKE) test
eval:
	python scripts/run_eval.py
graph:
	python scripts/render_graph.py
up:
	docker compose up --build
down:
	docker compose down -v
