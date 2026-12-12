# T17 - Documentation, architecture diagram, demo
**Goal:** Deliverables 2-5.  **Rubric:** Documentation 5%  **Depends on:** all  **Est:** 3h

## Checklist
- [ ] `docs/ARCHITECTURE.md` + diagram in `docs/diagrams/` (mermaid source + exported PNG): system context, LangGraph flow, retrieval, RLM, security layers.
- [ ] `docs/DESIGN_DECISIONS.md`: Gemini model rationale, memory design, hybrid alpha choice, namespace strategy, why single gateway for tools.
- [ ] `docs/SECURITY.md`: threat model + tests.
- [ ] `docs/ASSUMPTIONS_TRADEOFFS.md`: honest list (hardcoded auth, in-memory rate limiter, SQLite checkpointer, BM25 fitted offline, mock data, no streaming from sub-agents...).
- [ ] README: quickstart, demo users, screenshots, project map.
- [ ] Demo video (<= 45 min; aim 20-25): follow `docs/DEMO_SCRIPT.md`; upload as unlisted/public YouTube or Loom.
- [ ] LangSmith: show traces live; keep public share links in README.
- [ ] Make repo public; confirm no secrets in history (`git log -p | grep -i api_key`).

## Commit
`docs: architecture, design decisions, security, assumptions, demo script`
