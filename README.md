# AI Memory Graph

A document-aware chat app with Neo4j graph memory, Chroma retrieval, optional
web search, critic validation and saved private conversations.

## Current website

Sign in with **admin / admin** for the single-account testing phase. The account
database supports additional users, but public registration is disabled.

- **Chat** works without an upload or graph database connection.
- **Documents** answers using files saved in the selected chat.
- **Web search** explicitly searches with Tavily and validates cited answers.
- Upload files and see their tracked size in the left sidebar.
- Saved chats restore history and memory after signing in again.
- **Dev** reveals selected parser/agent outputs and an interactive stored graph.
- **Manage memory** deletes the selected chat's graph, vectors and history.
- **Benchmark comparison** opens the saved baseline and the exact 199-question,
  19-passage subset. One primary button starts a fresh run; interrupted runs
  can resume. Missing optional score measurements are shown as unavailable.

Each saved chat has its own graph ID and Chroma collection, checked against its
owner in SQLite. Files within one chat may share entities; use a separate chat
for each file when you need disjoint graphs. Demo and real data stay separate.

Document queries retrieve a bounded evidence pool once. The first draft uses a
small bundle, and critic retries reuse prepared reserves. Python and LangGraph
share the same agents and validators. `PIPELINE_ENGINE=auto` uses Python in the
CPU profile and LangGraph in the full profile when installed; Dev offers an
override. General chat uses Python. Workflow checkpoint/resume is not enabled.

## Local setup

Run these from this directory with Python 3.11+:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m streamlit run app/chatbot_app.py
```

Preserve an existing `.env` instead of overwriting it. Configure your model
provider privately there. For document mode, also configure Neo4j/Aura and Chroma.
The default embedding function downloads its model on first use. For the
scripted offline document demo, set `APP_DEFAULT_WORKSPACE=demo`; general model
chat and live web search require real services.

To use LangGraph, install `requirements-langgraph.txt`. It is optional; direct
Python remains available. To enable web search, set `ALLOW_WEB_SEARCH=1`,
`WEB_SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY`. General chat and document-only
mode do not perform web searches. File types: TXT, Markdown, PDF, DOCX, CSV, XLSX.
Scanned PDFs need OCR/Tesseract enabled in parser settings.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-langgraph.txt -r requirements-eval.txt
.\.venv\Scripts\python.exe -m pytest verification -q --basetemp=.pytest-temp-verification
```

The GitHub checkout also retains historical tests under `tests/`. CI runs both
`tests` and `verification`. Local tests use scripted/mocked external services;
they do not establish live model quality, AWS latency or production capacity.

## Deployment and limits

Read [website upgrade notes](docs/WEBSITE_UPGRADE.md) for persistence, deletion,
legacy-data migration limits, latency tradeoffs and hardware estimates.
Read [independent deployment](docs/INDEPENDENT_DEPLOYMENT.md) for HTTPS access,
background operation, restart after reboot and backups. Change the temporary
password with `python tools/manage_accounts.py password --username admin` before
opening public access.

Use GitHub as the source of truth and deploy a reviewed commit to AWS. EC2 file
edits do not automatically update GitHub. Never commit `.env`, uploads, user
databases or model weights. Keep SQLite, Neo4j and Chroma backups together.

This deployment uses one app process and a small corpus; it loads the graph's
memory state into the process. Horizontal scaling and large-corpus database-side
retrieval require further work. The new login does not automatically adopt the
old shared AWS graph. Deployment, DNS/TLS and reboot checks remain pending until
the updated app is applied and verified on AWS.

## Source ZIP and GitHub

The source handoff unzips into `working_project`. It includes the fixed benchmark
bundle, tests and deployment files; it excludes credentials, user databases,
uploads, model weights and `.git`. To update your existing GitHub repository,
copy these files into its local checkout while preserving `.git` and your private
`.env`, review the changes in GitHub Desktop, commit and push. GitHub access is
needed only if you ask the assistant to publish the commit or pull request for you.
