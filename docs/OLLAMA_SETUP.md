# Ollama setup on the cloud VM

Run the language model, embedding model, Chroma storage and application on the
cloud VM. The laptop is used for SSH, uploading the clean archive with SCP, and
opening the browser. It does not need Ollama, Python packages or model weights.

Start with [the cloud deployment walkthrough](CLOUD_DEPLOYMENT.md) to create the
VM, install Docker there, upload the archive, and prepare its private `.env`.
All install, build, model-download, warmup and inference commands below run
**inside the SSH session on the cloud VM**, from `working_project`.
These are instructions for future deployment, not a record of commands executed.

## 1. Choose one VM stack

For the free VM's memory budget, prefer **Aura Free for Neo4j**, with Ollama,
Chroma and the app on the VM. Configure the exact Aura URI and credentials using
section 4B of the cloud walkthrough. Keep these model settings in the VM's `.env`:

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_NUM_CTX=8192
LLM_TIMEOUT_SECONDS=180
LLM_MAX_RETRIES=1
LLM_FAKE=0
PIPELINE_ENGINE=direct
```

The compose file also supplies the private container hostname for Ollama.
All five model roles share these defaults unless you set QUERY_, EXTRACTION_,
GRAPH_, REASONING_, or CRITIC_ provider/model overrides. No OpenAI key is needed
for native self-hosted Ollama.

For the **Aura option**, run on the VM:

```bash
sudo docker compose -f compose.ollama.aura.yaml up -d ollama
sudo docker compose -f compose.ollama.aura.yaml exec ollama ollama pull qwen3:4b
sudo docker compose -f compose.ollama.aura.yaml exec ollama ollama show qwen3:4b
sudo docker compose -f compose.ollama.aura.yaml up -d --build app
```

Use `compose.ollama.aura.yaml` by itself. If you instead chose the all-in-one VM
stack with a Neo4j container, follow section 4A of the cloud walkthrough and use
`compose.ollama.yaml` in its commands. The two options have different graph
destinations; switching is not data migration.

Selected model: [qwen3:4b](https://ollama.com/library/qwen3:4b), Apache 2.0,
approximately 2.5 GB download. Download size is not total runtime memory.
The VM also needs memory for context, embeddings, Chroma and the app. A 16 GB
all-in-one CPU VM is a planning recommendation rather than a measured minimum;
the lower-memory Aura option still needs actual workload measurements.

## 2. Download embeddings and verify the full path on the VM

Chroma is embedded in the app process. Its database and the separate
all-MiniLM-L6-v2 embedding cache persist in VM Docker volumes. Both language-model
and embedding-model downloads happen on the VM.

For the Aura option, run these commands on the VM after the pull and build finish:

```bash
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli warmup
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli check --probe-model
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli ingest data/raw_documents/demo_atlas.txt
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli ask "Who manages Atlas?"
```

For the all-in-one option, use `compose.ollama.yaml` in those commands instead.
A readiness probe establishes connectivity and a tiny JSON reply. Confirm actual
ingestion has no errors or pending vectors, then compare the answer with its cited
source. Also check an absent fact, replacement and restart persistence as described
in the cloud walkthrough.

## 3. Open the VM application from the laptop

Only this connection command runs in laptop PowerShell; substitute the actual key,
user and VM address:

```powershell
ssh -i "C:\path\to\your-private-key" -L 8501:127.0.0.1:8501 ubuntu@YOUR_VM_IP
```

Open **http://127.0.0.1:8501** in the laptop browser while the SSH tunnel stays open.
That address forwards to the VM. Select **Neo4j + Chroma**, connect the workspace,
and upload a document. Parsing, model inference, embeddings and storage run on the
cloud side. The scripted Offline demo does not establish real-model validation.

## 4. Optional LangGraph on the VM

Set these values in the VM's `.env` before building its app image:

```dotenv
INSTALL_LANGGRAPH=true
PIPELINE_ENGINE=langgraph
```

Then rebuild the selected stack's app **on the VM**:

```bash
sudo docker compose -f compose.ollama.aura.yaml up -d --build app
```

Use `compose.ollama.yaml` for the all-in-one option. No laptop package installation
is required. Query nodes are `plan -> retrieve -> reason -> critic`, with bounded
`critic -> retry -> retrieve` or `critic -> finalize` routes. Ingestion wraps the
existing transactional sequence in one `transactional_ingestion` node.

## Troubleshooting on the VM

- Inspect the selected compose stack's service status and logs over SSH. The app
  calls `http://ollama:11434` inside Docker; the laptop's localhost is not its model
  server.
- HTTP 404: inspect the installed model tag inside the VM's Ollama container.
- Slow CPU or insufficient memory: reduce the corpus/workload or obtain a larger
  VM. A smaller context changes how much evidence can be retained and needs new
  quality checks; it is not a laptop fallback.
- JSON formatting alone does not validate facts or citations. The adapter requests
  `stream=false`, `think=false` and `format=json`, records token counts, and rejects
  output reported as token-limited. The existing schema/evidence checks still apply.
- Embedding download failure: inspect VM network/storage and retry VM warmup when
  ready. Changing embedding models requires a new collection and reingestion.

## Historical evidence and pending acceptance

On **28 October 2026**, preparation included limited local diagnostic calls using
already-installed alternative models. Those results are archived in
`output/progress/evidence/ollama_live_smoke.json` in the outer handoff; they are not
cloud acceptance. The selected Qwen3 download remained incomplete and was stopped;
its live validation is pending. The default MiniLM download was also incomplete.
Those downloads and all future model processing belong on the VM. No laptop model
installation, download or inference is part of this setup.

Official API references: [chat](https://docs.ollama.com/api/chat),
[structured outputs](https://docs.ollama.com/capabilities/structured-outputs),
[thinking controls](https://docs.ollama.com/capabilities/thinking).
