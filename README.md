# CB-Assist - Commercial Bank Enterprise Knowledge Assistant

Agentic RAG assistant (LangGraph + Gemini + Pinecone hybrid search + Recursive Language Model research agent) with RBAC, guardrails, LangSmith tracing, MCP tools and a transparent Streamlit UI.

> Status: scaffold. Start with [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md), track work in [docs/todo/README.md](docs/todo/README.md).

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
cp .env.example .env            # add GOOGLE_API_KEY, PINECONE_API_KEY, LANGSMITH_API_KEY
make smoke && make ingest
make mcp   # terminal 1
make api   # terminal 2
make ui    # terminal 3  -> http://localhost:8501
```
Or `docker compose up --build`.

## Demo users
| user | password | role |
|---|---|---|
| nimali.viewer | Viewer#2026 | viewer |
| kasun.analyst | Analyst#2026 | analyst |
| admin.root | Admin#2026 | admin |

## Repo map
```
src/cb_assistant/
  api/            FastAPI app, routes, SSE streaming          (T11)
  auth/           users, JWT, RBAC matrix                      (T03)
  security/       input/output guards, injection, rate limit   (T03, T06)
  retrieval/      chunking, embeddings, BM25, Pinecone, hybrid (T02, T04)
  memory/         checkpointer, summary, long-term store       (T07)
  tools/          gateway, knowledge search, python, MCP       (T05)
  agents/         LangGraph state, nodes, RLM                  (T08, T09)
  llm/            Gemini factory + prompts                     (T01)
  observability/  LangSmith, audit                             (T13)
mcp_server/       enterprise MCP server (dummy data)           (T05)
ui/               Streamlit app + activity panel               (T12)
data/             sample documents, MCP data, users, eval sets
docs/             architecture, decisions, security, todo/
tests/            unit, integration, eval
```

## Documents
- [Architecture](docs/ARCHITECTURE.md) | [Design decisions](docs/DESIGN_DECISIONS.md) | [Security](docs/SECURITY.md)
- [Assumptions & trade-offs](docs/ASSUMPTIONS_TRADEOFFS.md) | [Demo script](docs/DEMO_SCRIPT.md)
