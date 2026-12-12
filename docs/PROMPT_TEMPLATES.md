# Prompt templates (copy, fill the `<...>` placeholders, paste)

The prompts in `AGENT_WORKFLOW.md` were **examples for T02**. They are NOT global. Only the parts in `<angle brackets>` change per task; everything else is reused as is. `AGENTS.md` already carries the permanent rules, so the prompts stay short.

## 0. What you change per task
| Placeholder | How to fill it | Example (T02) |
|---|---|---|
| `<TASK>` | task id | `T02` |
| `<TASK_FILE>` | `docs/todo/` file name | `docs/todo/T02-ingestion.md` |
| `<DEPENDENCIES_DONE>` | the "Depends on" line of the task file; must be committed already | `T00, T01` |
| `<ARCH_SECTIONS>` | sections of `docs/ARCHITECTURE.md` from the table in AGENT_WORKFLOW.md | `section 4 (Retrieval)` |
| `<READ_FILES>` | the "Also read" column of that table | `src/cb_assistant/retrieval/*` |
| `<SAMPLE_DATA>` | the minimum sample data needed | `INC-2026-137.md, POL-INC-002.md, RB-001.md` |
| `<LIVE_APIS>` | which paid/live commands this task will need, or `none` | `make smoke, scripts/ingest.py --recreate` |

Pre-flight before pasting (30 seconds): `git status` clean, dependencies committed, `pytest -q` green, `.env` filled if the task uses live APIs.

---
## 1. Session starter (plan only)
```
You are a senior engineer on this repo. Read AGENTS.md first and follow it strictly.

Task: <TASK> - implement exactly what <TASK_FILE> describes, nothing from other tasks.
Prerequisites already done and committed: <DEPENDENCIES_DONE>.
  If a prerequisite module is missing or incomplete, STOP and tell me; do not build it yourself.

Read only: <TASK_FILE>, docs/ARCHITECTURE.md (<ARCH_SECTIONS>),
src/cb_assistant/{config,domain,errors}.py, <READ_FILES>, and sample data: <SAMPLE_DATA>.

Live-API policy: <LIVE_APIS>. Unit tests must use fakes. You may NOT run any live/paid/destructive command
(real Gemini/Pinecone calls, index recreation, deletes) without my explicit approval; before asking, state the
exact command, what it spends or deletes, and how to roll back.

Reply with: 1) your understanding in 5 lines, 2) plan: files to create/change + tests,
3) risks/unknowns + questions with your recommendation for each.
Do not write code until I say "go".
```

## 2. Approve and build
```
go. <ANSWERS_TO_YOUR_QUESTIONS>
Implement in small steps; after each module write its tests and run `ruff check . && pytest -q`.
If a library API is uncertain, verify it in the installed package source and tell me what you verified.
Update module docstrings (remove "Status: TODO"). Do not run live commands yet.
```

## 3. Verify (allow live run once tests are green)
```
Tests are green. You may now run: <EXACT_LIVE_COMMANDS>.
Show full output. Then run the acceptance criteria in <TASK_FILE> literally.
Tick only checklist items you verified; list anything not done or not verifiable.
```

## 4. Review (NEW session)
```
Act as a strict reviewer for <TASK>. Compare `git diff` with <TASK_FILE> and the hard rules in AGENTS.md.
Report by severity: missed checklist items; RBAC/security/async violations; blocking calls inside async def;
untested branches; hallucinated APIs; readability issues; scope creep beyond <TASK>.
Do not edit files.
```

## 5. Explain to defend
```
Explain <TASK> as if I must defend it in the interview: data flow, why each decision, 3 trade-offs,
what changes in production. Add it to docs/DESIGN_DECISIONS.md under the matching section.
```

## 6. Debug
```
Failing command: <CMD>
Output: <PASTE TRACEBACK>
Give 2-3 hypotheses with the evidence for each, fix the most likely with the smallest change, add a regression test.
```

---
## Filled example: T01 (do this BEFORE T02)
```
You are a senior engineer on this repo. Read AGENTS.md first and follow it strictly.

Task: T01 - implement exactly what docs/todo/T01-core.md describes, nothing from other tasks.
Prerequisites already done and committed: T00.
Read only: docs/todo/T01-core.md, .env.example, src/cb_assistant/{config,domain,errors,logging}.py,
src/cb_assistant/llm/gemini.py.
Live-API policy: none for tests. After tests pass I may allow one live call to Gemini through `get_chat_model`.
(then the same plan-only ending as template 1)
```

## Answers to the agent's T02 questions (paste if it asks again)
```
1. T01 route: (a). Stop T02 here. We do T01 first, commit it, then restart T02 in a fresh session.
2. "Accounts and smoke test" is the title of T00: create the Gemini, Pinecone and LangSmith accounts/keys, put them in .env,
   and have scripts/smoke_test.py prove each one connects. Nothing extra to build for T02 beyond using those keys.
3. Yes to `make smoke` after code and tests pass. Yes to ONE live `scripts/ingest.py --recreate` run after tests pass,
   but only against the dedicated index named in .env (PINECONE_INDEX=cb-knowledge). Show me the planned command first,
   print the ingestion report (docs, chunks, per-namespace counts), and do not loop or re-run it automatically.
Also: fit BM25 once on all chunks (global IDF) - docs/todo/T02-ingestion.md has been corrected; keep the docstring note.
```
