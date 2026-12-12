# Architecture (target design)

## 1. System context
```mermaid
flowchart LR
  U[Employee<br/>Viewer / Analyst / Admin] --> UI[Streamlit UI<br/>chat + activity panel]
  UI -- "REST + SSE" --> API[FastAPI async API<br/>JWT, RBAC, token bucket, request-id]
  API --> G[LangGraph engine<br/>multi-agent StateGraph]
  G --> LLM[(Gemini<br/>flash + pro)]
  G --> GW[ToolGateway<br/>authz, validate, timeout, audit]
  GW --> KS[Knowledge Search] --> PC[(Pinecone<br/>dense+sparse, namespaces)]
  GW --> PY[Python Analysis<br/>sandbox]
  GW --> MCP[MCP client] --> MS[Enterprise MCP server<br/>employees, services, incidents]
  GW --> ADM[Admin tools<br/>HITL]
  G --> MEM[(Memory<br/>SQLite checkpointer + user store)]
  G -. traces .-> LS[LangSmith]
  API -. logs/audit .-> LOG[(structured logs + audit)]
```

## 2. LangGraph flow
> Generated Mermaid source from the compiled `StateGraph`: [docs/diagrams/graph.mmd](diagrams/graph.mmd) (re-generate anytime with `python scripts/render_graph.py --output docs/diagrams/graph.mmd`).

```mermaid
flowchart TD
  S((START)) --> IG[input_guard]
  IG -- blocked --> R
  IG --> LM[load_memory]
  LM --> SUP[supervisor<br/>intent, decompose, route]
  SUP -- retrieval --> RET[retrieval agent]
  SUP -- research --> RES[research agent RLM]
  SUP -- tool --> TE[tool_executor]
  SUP -- direct --> V
  TE -- high risk --> HA[human_approval<br/>interrupt]
  HA --> TE
  RET --> V[validator<br/>grounding, citations, rbac]
  RES --> V
  TE --> V
  V -- "fail, retries<=2" --> SUP
  V -- ok --> R[response agent<br/>stream + citations]
  R --> MU[memory_update]
  MU --> E((END))
  RET -. error .-> FH[failure_handler]
  RES -. error .-> FH
  TE -. error .-> FH
  FH --> R
```

## 3. RLM research agent (inside `research` node)
```mermaid
flowchart TD
  Q[Task + principal] --> P[Planner LLM writes python search plan]
  P --> SB[AST sandbox executes plan<br/>helpers only]
  SB --> L[list_docs: metadata only]
  L --> F[filter by topic/date/dept RBAC]
  F --> B[batch ids]
  B --> A1[sub_agent batch 1<br/>depth+1]
  B --> A2[sub_agent batch 2]
  B --> A3[sub_agent batch n]
  A1 & A2 & A3 --> AG[aggregator<br/>group root causes + evidence]
  AG --> OUT[findings -> validator]
  A1 -. "too big? recurse" .-> A1
```

## 4. Retrieval
```mermaid
flowchart LR
  Q[query] --> D[Gemini embedding<br/>RETRIEVAL_QUERY 768d] --> W[alpha scaling]
  Q --> BM[BM25 encode_queries] --> W2[1-alpha scaling]
  W & W2 --> PQ[Pinecone query<br/>namespaces fan-out<br/>filter = RBAC AND user filters]
  PQ --> M[merge + dedupe] --> RR[rerank Gemini flash] --> TOP[top-n chunks + attribution]
```

## 5. Security layers
`input_guard (PII, injection heuristics/LLM)` -> `RBAC filter in retrieval` -> `spotlighted untrusted context` -> `ToolGateway (allowlist, role, schema, timeout, HITL)` -> `validator (grounding, no over-clearance evidence)` -> `citation validator` -> `output guard (PII, brand, schema)`.

## 6. Agent state ownership (butterfly-effect control)
| State key | Written by | Read by | Notes |
|---|---|---|---|
| principal | API layer only | everyone | immutable in graph |
| plan / route | supervisor | router edges | structured output |
| evidence | retrieval, research, tools | validator, response | reducer dedupes by id |
| findings | research | validator, response | includes `incomplete` flag |
| errors | any node | failure_handler, response | append-only reducer |
| validation | validator | router, response | pass/fail + reasons |
| final_answer | response | memory_update, API | only after validation |
