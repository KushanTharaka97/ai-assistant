# Beginner guide: finish T00 (keys, models, smoke test, GitHub)

All commands run in a terminal opened in the project folder:
```bash
cd /home/kushan/Documents/Assignments/cb-ai-assistant
```
Golden rule: keys live only in `.env` (git-ignored). Never paste them into chat, code, docs or commits.

---
## Step 1. Get the three API keys and put them in `.env`

### 1a. Gemini key -> `GOOGLE_API_KEY`
1. Open https://aistudio.google.com/apikey and sign in with a Google account.
2. Click **Create API key**. If asked, pick **Create API key in new project**.
3. Click the copy icon next to the key (starts with `AIza...`).

### 1b. Pinecone key -> `PINECONE_API_KEY`
1. Open https://app.pinecone.io and sign up (Google/GitHub login works). Choose the free **Starter** plan.
2. In the left menu click **API keys**. The page URL looks like `app.pinecone.io/organizations/.../projects/.../keys`.
3. Copy the key named `default` (or click **Create API key**).

### 1c. LangSmith key -> `LANGSMITH_API_KEY`
1. Open https://smith.langchain.com and sign up (free Developer plan).
2. Click the **gear icon (Settings)** at the bottom left, then **API Keys**.
3. Click **Create API Key**, type **Personal Access Token**, any name, then copy it (starts with `lsv2_pt_...`). It is shown only once.
4. EU-region account? Use https://eu.smith.langchain.com and set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` in `.env`.

### 1d. Paste them into `.env`
```bash
nano .env
```
Edit these three lines, with no spaces and no quotes around the value:
```
GOOGLE_API_KEY=AIza...your-key
PINECONE_API_KEY=pcsk_...your-key
LANGSMITH_API_KEY=lsv2_pt_...your-key
```
Save with `Ctrl+O`, `Enter`, then exit with `Ctrl+X`. (VS Code works too: open `.env`, edit, save.)

Check that the three are filled, without printing them:
```bash
grep -E "^(GOOGLE|PINECONE|LANGSMITH)_API_KEY=.+" .env | sed 's/=.*/=<set>/'
```
You should see 3 lines ending in `<set>`.

---
## Step 2. Check the Gemini model names
`.env` currently uses `gemini-2.5-flash` (fast), `gemini-2.5-pro` (synthesis), `gemini-embedding-001` (embeddings).

**Option A (website):** open https://ai.google.dev/gemini-api/docs/models and confirm those names exist.

**Option B (exact list for your key, recommended):**
```bash
set -a; . ./.env; set +a
curl -s "https://generativelanguage.googleapis.com/v1beta/models?key=$GOOGLE_API_KEY&pageSize=200" \
  | grep '"name"' | grep -E "gemini-(2|3)|embedding"
```
This prints names like `"name": "models/gemini-2.5-flash"`. Remove the `models/` prefix when writing `.env`.
Your key is never printed. If a name in `.env` is missing from the list, edit that line, e.g.:
```
GEMINI_FAST_MODEL=<name-from-list>
```
Keep `GEMINI_EMBEDDING_MODEL=gemini-embedding-001` and `EMBEDDING_DIM=768`.

---
## Step 3. Run the smoke test
```bash
make smoke
```
Success looks like:
```
✓ Gemini chat: gemini-2.5-flash replied 'Pong!'
✓ Gemini embedding: gemini-embedding-001 returned 768 dims
✓ Pinecone list_indexes: 0 index(es): none yet
✓ LangSmith list_projects: authenticated, first project: ...
4/4 checks passed
```
If a line is red:

| Message contains | Fix |
|---|---|
| `... is not set in .env` | That variable is empty; redo step 1d. |
| `API key not valid` / `401` / `403` | Key copied wrongly (extra space or missing characters); create a new one. |
| `404` / `not found` / `not supported` (Gemini) | Wrong model name; redo step 2. |
| `429` / `quota` / `RESOURCE_EXHAUSTED` | Free-tier rate limit; wait 1 minute and retry. |
| `TimeoutError` | Network slow or blocked; retry. |

Still stuck? Copy only the red lines (they never contain keys) and send them to me.

---
## Step 4. Create the public GitHub repo, then commit and push

### 4a. Tell git who you are (once per machine)
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```
Use the email of your GitHub account.

### 4b. Create the repo on GitHub
1. Sign in at https://github.com, then open https://github.com/new.
2. Repository name: `cb-ai-assistant`. Choose **Public**.
3. Leave **Add a README**, **.gitignore** and **license** UNCHECKED (the project already has them).
4. Click **Create repository**. Keep the page open; note the URL `https://github.com/<your-username>/cb-ai-assistant.git`.

### 4c. Create a token (GitHub no longer accepts passwords)
1. Open https://github.com/settings/tokens/new (classic token).
2. Note: `cb-ai-assistant push`; Expiration: 30 days; tick the **repo** scope.
3. Click **Generate token** and copy it (starts with `ghp_...`). Treat it like a password.

### 4d. Make sure no secret will be committed
```bash
git status --short | grep -E "\.env$|\.venv" ; echo "exit=$?"
```
Expected: no output, then `exit=1` (means `.env` and `.venv` are ignored). Then:
```bash
make check
```
Note: `make lint` currently reports 9 line-length errors in stub files from later tasks. That is known and does not block the commit. `make test` should pass.

### 4e. Commit
```bash
git add -A
git status          # review the list; there must be NO .env file in it
git commit -m "chore: scaffold project structure, sample banking data and task docs"
```

### 4f. Push
```bash
git remote add origin https://github.com/<your-username>/cb-ai-assistant.git
git branch -M main
git push -u origin main
```
When prompted: **Username** = your GitHub username, **Password** = the `ghp_...` token (not your GitHub password; nothing is shown while pasting, that is normal).

Open `https://github.com/<your-username>/cb-ai-assistant` and confirm the files are there and `.env` is NOT.

---
## Done checklist (T00)
- [ ] 3 keys set in `.env`
- [ ] Model names verified
- [ ] `make smoke` shows 4/4
- [ ] Public repo pushed

Then tell me, and I'll tick the remaining boxes in `docs/todo/T00-bootstrap.md`.
