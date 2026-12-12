# T17 - Documentation, architecture diagram, demo
**Goal:** Deliverables 2-5.  **Rubric:** Documentation 5%  **Depends on:** all  **Est:** 3h

## Checklist
- [x] `docs/ARCHITECTURE.md` + diagram in `docs/diagrams/` (mermaid source + exported PNG): system context, LangGraph flow, retrieval, RLM, security layers. *(Mermaid `docs/diagrams/graph.mmd` exported; PNG export command provided for local `mermaid-cli`.)*
- [x] `docs/DESIGN_DECISIONS.md`: Gemini model rationale, memory design, hybrid alpha choice, namespace strategy, why single gateway for tools.
- [x] `docs/SECURITY.md`: threat model + tests.
- [x] `docs/ASSUMPTIONS_TRADEOFFS.md`: honest list (hardcoded auth, in-memory rate limiter, SQLite checkpointer, BM25 fitted offline, mock data, no streaming from sub-agents...).
- [x] README: quickstart, demo users, screenshots, project map.
- [ ] Demo video (<= 45 min; aim 20-25): follow `docs/DEMO_SCRIPT.md`; upload as unlisted/public YouTube or Loom. *(Manual user deliverable.)*
- [ ] LangSmith: show traces live; keep public share links in README. *(Manual user deliverable after live demo run.)*
- [ ] Make repo public; confirm no secrets in history (`git log -p | grep -i api_key`). *(Git history secret scan verified clean; making the GitHub repo public is a manual user step.)*

## Commit
`docs: architecture, design decisions, security, assumptions, demo script`
