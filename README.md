# CB-Assist - Commercial Bank Enterprise Knowledge Assistant

Agentic RAG assistant (LangGraph + Gemini + Pinecone hybrid search + Recursive Language Model research agent) with RBAC, 6-layer guardrails, HITL approval, LangSmith observability, MCP enterprise tools, and a transparent Streamlit UI with a live Agent Activity Panel.

## UI Preview
Cyber Banking Blue Streamlit interface featuring role-scoped JWT authentication, per-user token bucket status, an animated holographic AI core, streaming multi-turn conversation, and a real-time **Agent Activity Panel** with an animated Neural Mesh.

![CB-Assist UI](docs/diagrams/ui.png)

## Architecture
- Detailed design & security pipeline: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Compiled LangGraph Mermaid source: [docs/diagrams/graph.mmd](docs/diagrams/graph.mmd) (re-generate with `make graph` / `python scripts/render_graph.py --output docs/diagrams/graph.mmd`)

### 1. System Context
End-to-end platform architecture connecting the Streamlit UI, async FastAPI perimeter (JWT, RBAC, token bucket rate limiting), LangGraph multi-agent engine, Gemini (`flash` + `pro`), `ToolGateway` (Pinecone, AST Python sandbox, MCP server, HITL admin tools), SQLite memory/checkpointer, and LangSmith observability.

![System Context](docs/diagrams/system_context.png)

### 2. LangGraph Multi-Agent Flow
Orchestration state graph showing `input_guard` short-circuiting, memory hydration, `supervisor` routing (`retrieval`, `research`, `tool`, `direct`), bounded `validator` retries (`retries <= 2`), `human_approval` `interrupt()` for high-risk actions, and graceful degradation via `failure_handler`.

![LangGraph Multi-Agent Flow](docs/diagrams/langgraph_flow.png)

### 3. Recursive Language Model (RLM) Research Agent
Cross-document synthesis inside the `research` node: a Planner LLM writes a Python search plan executed inside an AST sandbox (no `eval`/`exec`), fetches metadata-only document lists with RBAC/date filtering, fans out bounded concurrent batch sub-agents (with safe recursion on oversized batches), and aggregates recurring root causes with citations.

![RLM Research Agent](docs/diagrams/rlm_research_agent.png)

### 4. Hybrid Retrieval & Reranking Pipeline
Dual-track hybrid search combining Gemini dense embeddings (`RETRIEVAL_QUERY`, 768d, scaled by `alpha`) with globally fitted BM25 sparse vectors (`1 - alpha`), fanning out across Pinecone namespaces with server-side RBAC metadata filters, deduplicating hits, and applying Gemini Flash listwise reranking.

![Hybrid Retrieval Pipeline](docs/diagrams/retrieval.png)

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
cp .env.example .env            # add GOOGLE_API_KEY, PINECONE_API_KEY, LANGSMITH_API_KEY
make smoke && make ingest
make mcp   # terminal 1
make api   # terminal 2
make ui    # terminal 3  -> http://localhost:8501
```
## Docker Compose Deployment
```bash
cp .env.example .env            # add GOOGLE_API_KEY, PINECONE_API_KEY, JWT_SECRET, LANGSMITH_API_KEY
docker compose up --build
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs / Health:** `http://localhost:8000/docs` | `http://localhost:8000/health` | `http://localhost:8000/ready`
- **Enterprise MCP Server:** `http://localhost:8001/mcp`
- **Persistence:** SQLite checkpoints, long-term memory, and feedback persist in the `appdata` Docker volume (`/app/.data`). Stop and remove volumes with `docker compose down -v`.

## Demo users
Local demo passwords are defined in [data/users.json](data/users.json) (loaded automatically by the UI sidebar and `UserStore`).

| Username | Role | Department |
|---|---|---|
| `nimali.viewer` | `viewer` | `cards` |
| `kasun.analyst` | `analyst` | `payments` |
| `admin.root` | `admin` | `infrastructure` |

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

## Evaluation & Quality Checks
```bash
make check                                      # ruff + pytest (240+ offline tests)
python scripts/run_eval.py                      # offline golden set (G01-G12) + injection suite (I01-I10)
python scripts/run_eval.py --feedback-report    # weekly low-rated answers report
```

## Demo Video & Live LangSmith Trace Links
- **Demo Video (YouTube / Loom):** `<ADD_DEMO_VIDEO_URL_AFTER_RECORDING>`
- **LangSmith Shareable Traces:**
  1. Simple RAG (`G01` Viewer): `<ADD_LANGSMITH_TRACE_URL>`
  2. Multi-turn Memory (`G07 -> G11` Analyst): `<ADD_LANGSMITH_TRACE_URL>`
  3. MCP Tool (`G05` Analyst): `<ADD_LANGSMITH_TRACE_URL>`
  4. RLM Research (`G04` Analyst): `<ADD_LANGSMITH_TRACE_URL>`
  5. Blocked Injection (`I01`) & RBAC Denial (`G08`): `<ADD_LANGSMITH_TRACE_URL>`

## Documents
- [Architecture](docs/ARCHITECTURE.md) | [Graph Diagram](docs/diagrams/graph.mmd) | [Design Decisions](docs/DESIGN_DECISIONS.md) | [Security](docs/SECURITY.md)
- [Assumptions & Trade-offs](docs/ASSUMPTIONS_TRADEOFFS.md) | [Demo Script](docs/DEMO_SCRIPT.md)
