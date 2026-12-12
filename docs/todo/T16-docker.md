# T16 - Docker Compose deployment (bonus)
**Goal:** `docker compose up` brings up mcp + api + ui.  **Rubric:** Bonus  **Depends on:** T11, T12, T05  **Est:** 1.5h

## Checklist
- [ ] Finish `docker/Dockerfile` (non-root, slim, pip cache layer).
- [ ] Healthchecks; `depends_on: condition: service_healthy`.
- [ ] `.env` via `env_file`, never baked into image; `.dockerignore`.
- [ ] Persist `.data` volume (checkpoints, memory).
- [ ] README: `docker compose up --build`, URLs, demo credentials.

## Commit
`feat(deploy): docker compose for api, ui and mcp server`
