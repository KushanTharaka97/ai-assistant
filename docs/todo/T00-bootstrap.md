# T00 - Bootstrap, accounts and smoke test
**Goal:** Working repo, venv, all external accounts reachable.  **Rubric:** Code Quality 5%  **Depends on:** none  **Est:** 1h

## Checklist
- [ ] `git init`, first commit with scaffold; create PUBLIC GitHub repo and push (deliverable #1).
- [x] Create venv, `pip install -e ".[dev]"`.
- [ ] Copy `.env.example` -> `.env`; fill GOOGLE_API_KEY (AI Studio), PINECONE_API_KEY, LANGSMITH_API_KEY.
- [x] Implement `scripts/smoke_test.py`: (a) Gemini chat "ping", (b) one embedding with `output_dimensionality=768`, (c) Pinecone `list_indexes`, (d) LangSmith client `list_projects`.
- [ ] Confirm exact Gemini model names in AI Studio and update `.env`.
- [x] Add `ruff` + `pytest` to a pre-commit hook or `make lint`. (Done: `make check` = lint + test.)

## Acceptance
`make smoke` prints 4 green checks.

## Commit
`chore: scaffold project structure, sample banking data and task docs`
