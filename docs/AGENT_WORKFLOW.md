# Working with an LLM coding agent - playbook
> The example prompts below are specific to T02. For the reusable template with placeholders, see [PROMPT_TEMPLATES.md](PROMPT_TEMPLATES.md).

## The loop (repeat per task Txx)
```
1 PLAN    -> agent reads task file + listed folders, replies with a plan   (you review)
2 BUILD   -> agent implements + writes tests                               (small steps)
3 VERIFY  -> agent runs ruff + pytest + the task's acceptance command      (you read output)
4 REVIEW  -> fresh session / second pass reviews the diff against the task (finds shortcuts)
5 COMMIT  -> you read the diff, then commit with the task's message        (you own the history)
```
Rules of thumb
- One task per session; start a NEW session for the next task (keeps context small). Carry state via files (`AGENTS.md`, task file checkboxes, docs), not chat history.
- Always say "plan first, do not write code yet" for T02, T04, T05, T08, T09 (the risky ones).
- You must be able to explain every file (the assignment grades explainability). After each task ask the agent: "Explain this module to me as if I must defend it in an interview, and list 3 trade-offs."
- Commit after every green task. Never let the agent push or commit unattended (history is graded).
- Never paste real keys into chat. Keys live only in `.env` (git-ignored).

## Prompt templates

### A. Session starter (paste once per session)
```
You are a senior engineer on this repo. Read AGENTS.md first and follow it strictly.
Task: implement T02 from docs/todo/T02-ingestion.md.
Read only: docs/todo/T02-ingestion.md, docs/ARCHITECTURE.md (section 4), src/cb_assistant/{config,domain,errors}.py,
src/cb_assistant/retrieval/*, and 3 sample files in data/documents/ (one incident, one policy, one runbook).
First reply with: (1) your understanding in 5 lines, (2) the plan with files and tests, (3) risks/unknowns.
Do not write code until I say "go".
```

### B. Build
```
go. Implement the plan in small steps. After each module: write its tests, run `ruff check . && pytest -q`.
Stop and ask if a library API is uncertain - verify against the installed package source rather than guessing.
```

### C. Verify
```
Run the acceptance criteria of docs/todo/T02-ingestion.md literally and show me the command output.
Tick only the checklist boxes you actually verified. List anything not done.
```

### D. Review (new session, different "hat")
```
Act as a strict reviewer. Compare `git diff` against docs/todo/T02-ingestion.md and AGENTS.md hard rules.
Report: (a) missed checklist items, (b) security/RBAC/async violations, (c) untested branches, (d) readability issues,
(e) anything that looks hallucinated (APIs that don't exist). Do not edit files; output findings by severity.
```

### E. Explain-to-defend
```
Explain the design of what we just built for the interview: data flow, why each decision, 3 trade-offs,
and what would change for production. Write it into docs/DESIGN_DECISIONS.md section <n>.
```

### F. Debugging
```
Here is the failing command and full traceback: <paste>. Form 2-3 hypotheses, state which evidence supports each,
then fix the most likely one with the smallest change. Add a regression test.
```

## What to give the agent per task (folders / files to read)
Always: `AGENTS.md`, the task file `docs/todo/Txx-*.md`, `src/cb_assistant/{config,domain,errors}.py`.

| Task | Also read (context) | Writes to |
|---|---|---|
| T00 | `pyproject.toml`, `.env.example`, `Makefile` | `scripts/smoke_test.py` |
| T01 | `.env.example` | `config.py logging.py errors.py domain.py llm/gemini.py` |
| T02 | `ARCHITECTURE.md` s4; 3 sample docs in `data/documents/` (incident, policy, runbook) | `retrieval/{models,chunking,embeddings,sparse,pinecone_store,ingest}.py`, `scripts/ingest.py` |
| T03 | `data/users.json`, `todo/T03` role matrix | `auth/*`, `security/rate_limiter.py`, `tests/unit/test_{rbac,rate_limiter}.py` |
| T04 | `retrieval/*` (T02 output), `auth/rbac.py` | `retrieval/{filters,hybrid,reranker}.py` |
| T05 | `data/mcp/*.json`, `auth/rbac.py`, `retrieval/hybrid.py` | `tools/*`, `mcp_server/*` |
| T06 | `security/*` stubs, `data/eval/injection_prompts.jsonl`, `data/eval/poisoned_doc.md`, `tools/gateway.py` | `security/*`, `docs/SECURITY.md` |
| T07 | `ARCHITECTURE.md` s6, `agents/state.py` stub | `memory/*`, `agents/nodes/{load_memory,memory_update}.py` |
| T08 | `ARCHITECTURE.md` s1-2,6; `retrieval/hybrid.py`, `tools/gateway.py`, `memory/*`, `security/*`, `llm/prompts/*` | `agents/{state,events,graph}.py`, `agents/nodes/*`, `llm/prompts/*.md` |
| T09 | `ARCHITECTURE.md` s3; `agents/state.py`, `retrieval/hybrid.py`; `data/documents/incidents/` (2 files); golden G04 in `data/eval/golden_questions.jsonl` | `agents/rlm/*`, `llm/prompts/rlm_*.md` |
| T10 | `tools/gateway.py`, `agents/graph.py` | `agents/nodes/human_approval.py` + wiring |
| T11 | `agents/graph.py`, `agents/events.py`, `auth/deps.py` | `api/*` |
| T12 | `api/schemas.py` (SSE contract), `agents/events.py` | `ui/*` |
| T13 | `agents/graph.py`, `retrieval/hybrid.py`, `tools/gateway.py` | `observability/*`, small `@traceable` edits |
| T14 | all node files, `tools/mcp_client.py` | `agents/nodes/failure_handler.py`, breaker utils, `tests/integration/test_failure_modes.py` |
| T15 | `data/eval/*`, `api/routes/chat.py` | `scripts/run_eval.py`, `feedback/*`, tests |
| T16 | `docker-compose.yml`, `docker/Dockerfile`, `Makefile` | `docker/*`, compose |
| T17 | `docs/*`, `README.md`, LangSmith share links | `docs/*`, `README.md` |

Tell the agent to ignore: `.venv/`, `.data/`, `__pycache__/`, `data/documents/**` beyond the samples (token waste).

## Search commands the agent (or you) can use to orient quickly
```bash
grep -rn "TODO\|Status: TODO" src ui mcp_server | head -50       # remaining work
grep -rn "Task: T05" src mcp_server ui scripts tests              # every file owned by a task
ls docs/todo; sed -n 1,80p docs/todo/T05-tools-mcp.md
git diff --stat; git log --oneline | head
python - <<'PY'
import inspect, langgraph; print(langgraph.__file__)             # verify APIs from installed source
PY
```

## Guard against typical LLM failure modes
| Failure | Countermeasure |
|---|---|
| Hallucinated LangGraph / Pinecone / MCP API | AGENTS.md rule + ask for verification from installed source; run the code, don't trust it |
| Doing more than asked / refactoring other tasks | "One task" rule, review prompt D, small diffs |
| Tests that assert nothing / mock everything | In review ask "which test fails if I delete the RBAC filter?" |
| Security shortcuts (trusting LLM role, filters) | hard rules + dedicated tests (viewer must not see INC-2026-118) |
| Changing expected data to pass tests | AGENTS.md "do not" rule; you inspect `git diff data/` |
| Context bloat -> forgetful agent | new session per task; state lives in files |
| Silent sync calls blocking the event loop | review prompt checks for blocking SDK calls in `async def` |

## Suggested order with prompts (cheat sheet)
1. "Implement T00 (smoke_test.py) - plan first." -> you run `make smoke` yourself with real keys.
2. T01 -> T03 -> T02 -> T04 (auth before retrieval filter). Demo checkpoint M1: viewer vs analyst search.
3. T05 -> T06 -> T07 -> T08. After T08 ask: "Write an integration test with a fake chat model for the retrieval route and the validator retry loop."
4. T09 -> T11 -> T12 -> T13. Run G04 as analyst and inspect LangSmith.
5. T14 -> T15 -> T10 -> T16 -> T17.

## Optional: parallel agents (only after T08 is stable)
Independent branches that don't touch the same files: `T12 UI` || `T13 observability` || `T16 docker` || `T17 docs`. Use `git worktree add ../cb-t12 -b feat/t12-ui` per agent, merge sequentially, rerun `pytest`.
