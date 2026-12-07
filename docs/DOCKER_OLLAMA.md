# Private cloud VM demonstration

The laptop is an SSH/SCP/browser client only. Run every Docker installation,
image build, model pull, embedding warmup and inference command **on the cloud
VM through SSH**. Do not install Docker/Ollama or download models on the laptop
for this workflow. The commands below describe future deployment work.

Use a VM with persistent disk and enough RAM for a small CPU language model,
Neo4j, Chroma embeddings, and one Streamlit process. Start with a short corpus
and one user. A 16 GB RAM VM is a planning recommendation, not a measured minimum.
The CPU setup has no hourly GPU cost, but multi-agent answers may be slow.

For a free 2 CPU / 12 GB VM, start with the separate `compose.ollama.aura.yaml`
option to keep Neo4j in Aura Free and save VM memory. Follow section 4B of
[the cloud deployment walkthrough](CLOUD_DEPLOYMENT.md) for credentials, startup,
and switching commands. Use that compose file by itself; the instructions below
describe the alternative all-in-one stack with a Neo4j container on the VM.

Install Docker Engine and Compose on the VM from their official installation
instructions. Upload this clean folder with SCP, excluding any private `.env`,
then run the following inside the VM's SSH session, from `working_project`:

```bash
cp .env.ollama.example .env
# Edit .env and set a private NEO4J_PASSWORD before continuing.
sudo docker compose -f compose.ollama.yaml up -d neo4j ollama
sudo docker compose -f compose.ollama.yaml exec ollama ollama pull qwen3:4b
sudo docker compose -f compose.ollama.yaml up -d --build app
sudo docker compose -f compose.ollama.yaml exec app python -m src.cli warmup
sudo docker compose -f compose.ollama.yaml exec app python -m src.cli check --probe-model
```

Compose overrides the template's `.env` hostnames with internal service names, so the
app reaches `neo4j:7687` and `ollama:11434` inside Docker. Chroma is embedded in
the app process and stored on the `app_data` volume. Model downloads have separate
persistent volumes. This is one app worker and one shared corpus.

Only this SSH command runs on the Windows laptop. Substitute the VM connection
details and keep the tunnel open:

```powershell
ssh -L 8501:127.0.0.1:8501 YOUR_VM_USER@YOUR_VM_IP
```

Open http://127.0.0.1:8501 and select **Neo4j + Chroma**. All service ports bind to
VM loopback; do not change these to `0.0.0.0` for a public demo. This compose file
uses APP_ENV=local with no login; `local` names the private authentication mode,
while the application and its models still run on the VM. The teacher can watch
the shared screen. For separate teacher access,
configure team OIDC/allowlist and HTTPS before exposing the app.

To add optional LangGraph to the Docker image, set these values in the VM's `.env`:

```dotenv
INSTALL_LANGGRAPH=true
PIPELINE_ENGINE=langgraph
```

Then rebuild the app on the VM. The Docker build installs the optional dependency only when
requested. LangGraph package installation and architecture-specific dependency
compatibility must be checked on the chosen VM (especially ARM).

## Persistence and release checks

Restarting containers keeps named volumes. `docker compose down -v` deletes named
volumes and must not be used when preserving the corpus. Test backups and restore
before relying on this VM. Pin verified image digests for a longer-lived deployment.

The Compose file pins Ollama 0.24.0 and
Neo4j 5.26 Community. Pulling, building, health checks, memory use, disk use, restart
persistence and full live document QA are deployment gates until actually verified.
Do not interpret the existence of a Compose file as a deployed or tested cloud stack.

The 28 October 2026 preparation diagnostics are historical evidence only. The
selected `qwen3:4b` model and default MiniLM embeddings did not finish downloading
then; their downloads and live acceptance remain to be performed on the cloud VM.

Use the original `docs/deployment_checklist.md` for team access requirements and
larger-corpus limitations. Public per-user isolation and quotas are not implemented.
