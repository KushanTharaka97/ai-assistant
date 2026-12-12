# T16 - Docker Compose deployment (bonus)
**Goal:** `docker compose up` brings up mcp + api + ui.  **Rubric:** Bonus  **Depends on:** T11, T12, T05  **Est:** 1.5h

## Checklist
- [x] Finish `docker/Dockerfile` (non-root, slim, pip cache layer).
- [x] Healthchecks; `depends_on: condition: service_healthy`.
- [x] `.env` via `env_file`, never baked into image; `.dockerignore`.
- [x] Persist `.data` volume (checkpoints, memory).
- [x] README: `docker compose up --build`, URLs, demo credentials.

## Commit
`feat(deploy): docker compose for api, ui and mcp server`
