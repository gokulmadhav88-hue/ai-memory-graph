# Deploy the project on a cloud VM

Install and run the LLM, embedding model, app and databases on cloud services.
Your laptop is only an upload/SSH/browser client. The saved tests describe prior
validation; do not install or run models locally to follow this walkthrough.
No cloud account or VM has been created by this handoff.

## 1. Obtain the cloud machine

First try Oracle Cloud Always Free in your account's home region. Current allowance,
capacity and alternatives are in [the cost comparison](CLOUD_AND_MODEL_GUIDE.md).
For a free demonstration select an eligible Ampere A1 VM with **2 OCPUs / 12 GB**,
Ubuntu 24.04 ARM64, and a boot disk that stays within your remaining free storage
pool. Confirm the console's Always Free eligibility and account limits before launch.
Do not substitute an E2 Micro: its memory is inadequate for this stack.

Use the console's Compute -> Instances -> Create instance workflow. Select Ubuntu,
the eligible A1 shape, a network with internet connectivity, an SSH public key,
and a public IP for your SSH connection. Save the private key on your own laptop.
Allow SSH from your address; the app and databases will be reached through a tunnel.
Keep the private key out of this project folder and any upload/archive.

For this 12 GB budget, **Aura Free for Neo4j plus Ollama/Chroma/app on the VM** is
the preferred starting configuration to save VM memory. The executable setup is
in section 4B below. Running every component on the VM is an alternative in 4A;
available RAM and CPU latency must be measured with your actual corpus.

If A1 capacity is unavailable, retry later or obtain an available 16-24 GB paid VPS
quote. The price comparison lists pre-tax starting prices and contract caveats.
The app, Chroma, Ollama and Neo4j use persistent disk; the model runs on the cloud
CPU. The laptop is only a browser/SSH client after deployment.

Official references: [Oracle instance creation](https://docs.oracle.com/en-us/iaas/Content/Compute/Tasks/launchinginstance.htm),
[instance connection](https://docs.oracle.com/en-us/iaas/Content/Compute/Tasks/accessinginstance.htm).

## 2. Connect and install Docker

Use the VM's connection instructions to substitute the real key path and public IP:

```powershell
ssh -i "C:\path\to\your-private-key" ubuntu@YOUR_VM_IP
```

On a fresh Ubuntu 24.04 VM, use Docker's official apt repository. If the VM already
has Docker or conflicting container packages, follow the complete official guide
instead of layering another installation over it.

```bash
sudo apt update
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: noble
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo docker run hello-world
```

These commands target Ubuntu 24.04 specifically. [Official Docker Ubuntu instructions](https://docs.docker.com/engine/install/ubuntu/).

## 3. Upload only the clean code

From a **new Windows PowerShell window** in the outer project folder, upload the
provided clean archive. Replace the sample key/IP; do not upload a virtual environment.

```powershell
scp -i "C:\path\to\your-private-key" output/progress/AI_Memory_Graph_Working_Project.zip ubuntu@YOUR_VM_IP:~/
```

On the VM:

```bash
sudo apt install -y unzip
unzip AI_Memory_Graph_Working_Project.zip
cd working_project
cp .env.ollama.example .env
chmod 600 .env
nano .env
```

Set a new private `NEO4J_PASSWORD` (at least 12 characters is a practical choice),
keep `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen3:4b`, and select either `direct` or
`langgraph` for `PIPELINE_ENGINE`. For LangGraph also set `INSTALL_LANGGRAPH=true`.
The compose file replaces laptop addresses with private container service names.

## 4A. All-in-one option: Neo4j, Ollama and app on the VM

Run **on the VM**, from `working_project`:

```bash
sudo docker compose -f compose.ollama.yaml up -d neo4j ollama
sudo docker compose -f compose.ollama.yaml exec ollama ollama pull qwen3:4b
sudo docker compose -f compose.ollama.yaml up -d --build app
sudo docker compose -f compose.ollama.yaml exec app python -m src.cli warmup
sudo docker compose -f compose.ollama.yaml exec app python -m src.cli check --probe-model
sudo docker compose -f compose.ollama.yaml exec app python -m src.cli ingest data/raw_documents/demo_atlas.txt
sudo docker compose -f compose.ollama.yaml exec app python -m src.cli ask "Who manages Atlas?"
sudo docker compose -f compose.ollama.yaml ps
```

The graph record and vector index belong to this cloud VM. Chroma is embedded in
the Python app; you do not need a separate Chroma hosting account. Named volumes
retain Neo4j data, app/Chroma data, model weights and embedding weights.

The first image build and both model downloads need internet and can take time.
On ARM, a dependency/image may need an architecture-compatible build; this is an
explicit deployment validation gate. The supplied CPU stack has not been built or
run on an actual cloud VM in this handoff.

## 4B. Lower-memory option: Aura Free + Ollama/Chroma/app on the VM

Choose this option instead of 4A for a fresh deployment. Create an **AuraDB Free**
instance in the Neo4j Aura console and save its generated connection credentials
privately. The free service has capacity and idle-pause limits; keep the original
source documents so they can be reingested. Aura only hosts the graph; the VM
still runs the language model, app and persistent Chroma index.

If switching from an already-running 4A stack, stop its app and local database
**before changing configuration or starting the Aura stack**:

```bash
sudo docker compose -f compose.ollama.yaml stop app neo4j
```

On the VM, edit `.env` to use the exact URI, username and password supplied by Aura:

```dotenv
NEO4J_URI=neo4j+s://YOUR_INSTANCE.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=YOUR_PRIVATE_AURA_PASSWORD
NEO4J_DATABASE=neo4j
NEO4J_GRAPH_ID=memory_graph_aura
CHROMA_COLLECTION=memory_graph_aura
```

Replace the sample values before running these commands. Permit outbound internet
connectivity to Aura and use its encrypted `neo4j+s` URI. Keep `LLM_PROVIDER=ollama`,
`LLM_MODEL=qwen3:4b` and the other settings from `.env.ollama.example`.

Use the standalone Aura compose file **by itself**, not combined with the local
Neo4j compose file:

```bash
sudo docker compose -f compose.ollama.aura.yaml up -d ollama
sudo docker compose -f compose.ollama.aura.yaml exec ollama ollama pull qwen3:4b
sudo docker compose -f compose.ollama.aura.yaml up -d --build app
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli warmup
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli check --probe-model
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli ingest data/raw_documents/demo_atlas.txt
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli ask "Who manages Atlas?"
sudo docker compose -f compose.ollama.aura.yaml ps
```

No Neo4j container is defined in this stack. Its app receives the Aura URI from
`.env`; it does not override it with `neo4j://neo4j:7687`. The same three named
volumes persist Ollama weights, app/Chroma data, and embedding weights. With both
compose files in this folder and no custom project-name flag, their matching
volume names are reused.

Switching to Aura changes the database destination; it does **not** migrate the old
graph. The new graph ID and Chroma
collection avoid mixing the old graph's vectors with the Aura corpus. Reingest your
source documents into Aura and verify cited answers. The old local database volume
is retained for recovery; do not delete it as part of switching.

Official guides: [Create an Aura instance](https://neo4j.com/docs/aura/getting-started/create-instance/),
[connect to an instance](https://neo4j.com/docs/aura/getting-started/connect-instance/),
[Aura network ports](https://neo4j.com/docs/aura/security/ip-addresses/).

## 5. Open the cloud app from your laptop

Keep this PowerShell connection open:

```powershell
ssh -i "C:\path\to\your-private-key" -L 8501:127.0.0.1:8501 ubuntu@YOUR_VM_IP
```

Visit **http://127.0.0.1:8501** in the laptop browser. This address is the tunnel:
the app, LLM inference and databases execute on the cloud machine. Select
**Neo4j + Chroma**, connect the workspace, and try a cited answer. The Offline demo
option uses scripted data and should not be used to claim live-model validation.

This private teacher demonstration needs only the cloud SSH port. To give the
teacher an independent public URL, complete the existing team OIDC/email allowlist,
HTTPS/reverse-proxy and login tests in `deployment_checklist.md` before publishing.
The current compose file uses local authentication mode behind loopback/tunnel.

## 6. Prove persistence and record progress

Restart containers without deleting volumes, reconnect, and ask the same question.
Verify the answer cites the ingested source. Also ask for a fact absent from the
document and confirm an insufficient-evidence response. Record actual CPU latency
and peak memory before the classroom presentation.

```bash
sudo docker compose -f compose.ollama.yaml restart
sudo docker compose -f compose.ollama.yaml logs --tail=80 app
```

For option 4B, replace `compose.ollama.yaml` with `compose.ollama.aura.yaml` in
these operational commands. The SSH tunnel and browser workflow are the same.

Keep one user/process and a small corpus initially. If 12 GB runs short with the
all-in-one stack, use option 4B or a larger VPS. If the Aura configuration also
runs short, the model/context/app workload needs a larger VM or smaller evaluated
model. Save actual connection credentials privately on the cloud VM.

Back up the database and vector data together while writes are paused and test
restoration. Container restart retains named volumes; deleting a VM or its volumes
does not. Do not use `docker compose down -v` when you need to retain project data.

See [Docker details](DOCKER_OLLAMA.md) and [validation scope](HANDOFF_VALIDATION.md).
