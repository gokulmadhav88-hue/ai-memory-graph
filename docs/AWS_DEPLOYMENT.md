# AWS deployment: Free plan, Stockholm, cloud-only execution

Prepared for your selected **Free account plan** and **eu-north-1 (Stockholm)**.
The user has launched graphbot, connected by SSH, installed Docker and run a
successful cloud ingestion. Current power state must be checked in the console.
Optimization changes still require deployment and a fresh cloud measurement;
see OPTIMIZATION_AND_BENCHMARK.md for the current update and next test sequence.
Nothing below requires installing/running a model on your laptop.

## The first deployment

```text
Laptop browser -- SSH tunnel --> AWS EC2: Streamlit chat + live pipeline view
                                 |-> Ollama + Qwen3 4B (cloud CPU inference)
                                 |-> Chroma + MiniLM embeddings (persistent EBS)
                                 `-> Neo4j Aura Free (hosted graph database)
```

Use **m7i-flex.large**, a 2-vCPU / 8-GiB CPU instance, only if the launch screen
marks it Free-tier eligible and available to your account. AWS lists the family
in Stockholm. Its Free-tier eligibility means eligible usage consumes the credit
balance; it is not unlimited free six-month compute. This is an 8-GiB small-corpus
trial, not a measured performance guarantee. Keep one user and small documents.
CPU response time, memory and model quality must be checked after deployment.

We keep Neo4j in Aura Free to conserve EC2 RAM. A separate Neo4j container on EC2
is supported by the existing all-in-one compose, but is not the first 8-GiB trial.
Chroma is embedded in the Python app and needs no separate database account.
Ollama loads one model and processes one inference request at a time.

Keep Stockholm for this setup. Physical residence in Kerala does not require
moving existing resources. Do not activate Advanced Features or upgrade the
account just to follow this walkthrough. GPU EC2 is a later paid-plan option.

Sources: [EC2 Free-tier eligibility](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html),
[M7i-flex specifications](https://aws.amazon.com/ec2/instance-types/m7i/),
[regional support](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-regions.html),
[Free-tier FAQ](https://aws.amazon.com/free/free-tier-faqs/).

## 1. Review your credits and choose the VM

In AWS Billing, check your current plan and actual credit balance/expiry. Set
budget notifications for the amount you intend to spend. Alerts have a delay
and are not a hard spending cap. Leave the account on the selected Free plan.

In the AWS Console, select **Europe (Stockholm), eu-north-1**, then:

1. Open **EC2 -> Instances -> Launch instances**.
2. Name: `ai-memory-graph-demo`.
3. Select the official **Ubuntu Server 24.04 LTS**, **64-bit x86** image from
   Quick Start. Avoid a paid Marketplace image for this CPU setup.
4. Instance type: **m7i-flex.large**, provided the console confirms eligibility.
   If unavailable or disallowed, pause here and check the exact message; do not
   substitute a micro instance for the model or upgrade the plan automatically.
5. Create an RSA **.pem key pair**. Save the private file outside this project
   folder, for example in your laptop's Downloads or SSH-key folder.
6. Network: a public subnet with a public IPv4 address so your laptop can SSH.
7. Security group: allow **SSH / TCP 22 / My IP**. Keep the app and database ports
   private; the SSH tunnel below supplies browser access.
8. Storage: a **50-GiB gp3 EBS root volume** is a planning allowance for the OS,
   Docker images, model weights and a small corpus. Confirm its estimated credit
   consumption before launch. It is not an extra free-storage promise.
9. Review the estimate, image, instance, network and storage, then launch when
   they match your budget and account eligibility.
10. Wait for instance checks to pass. Record its public IPv4/DNS and instance ID.

The .pem file is your private SSH key; keep it out of the code archive and chat.
AWS makes the private key available only when it is created.

Sources: [launch instructions](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/LaunchingAndUsingInstances.html),
[key pairs](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/create-key-pairs.html),
[SSH security-group rules](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/security-group-rules-reference.html),
[budget behavior](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html).

## 2. Upload the clean project and connect

Use the newest `output/progress/AI_Memory_Graph_Working_Project.zip` from this
handoff. It contains the clean code, AWS configuration and live inspector. It
does not contain model weights, credentials, databases, or the old test folders.

Run the following from **Windows PowerShell on the laptop**, in the outer project
folder. Replace the key path and address with the actual values from your VM:

```powershell
scp -i "C:\path\to\your-key.pem" "output\progress\AI_Memory_Graph_Working_Project.zip" ubuntu@YOUR_EC2_PUBLIC_IP:~/
ssh -i "C:\path\to\your-key.pem" ubuntu@YOUR_EC2_PUBLIC_IP
```

If SSH reports a private-key permission error, stop and use AWS's Windows SSH-key
permission instructions for that exact file. Do not send the private key here.

Everything in the following sections runs **inside this SSH session on EC2**.

## 3. Install Docker on the EC2 VM

These commands target a fresh **Ubuntu 24.04** VM. If Docker is already installed,
check the official guide before layering another installation over it.

```bash
sudo apt update
sudo apt install -y ca-certificates curl unzip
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
unzip AI_Memory_Graph_Working_Project.zip
cd working_project
```

Official reference: [Docker installation on Ubuntu](https://docs.docker.com/engine/install/ubuntu/).

## 4. Create Neo4j Aura Free and configure the VM

In your browser, create a **Neo4j AuraDB Free** instance. Use the actual generated
URI, username and password; keep them private. If it offers a region near
Stockholm, prefer that, but use whichever Free region is actually available.

Back in the **EC2 SSH session**:

```bash
cp .env.aws.example .env
chmod 600 .env
nano .env
```

Fill the blank `NEO4J_URI` and `NEO4J_PASSWORD`. The relevant settings are:

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_NUM_CTX=8192
LLM_TIMEOUT_SECONDS=600
LLM_MAX_RETRIES=0
INSTALL_LANGGRAPH=true
PIPELINE_ENGINE=langgraph
NEO4J_URI=neo4j+s://YOUR_INSTANCE.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=YOUR_PRIVATE_AURA_PASSWORD
NEO4J_DATABASE=neo4j
NEO4J_GRAPH_ID=aws_memory_graph
CHROMA_COLLECTION=aws_memory_graph
```

Use the actual Aura connection values and leave the rest of the AWS template in
place. The template's 600 seconds is a **per-call timeout**, not an entire-question
deadline. CPU processing may take several minutes across multiple agent calls.
Optional LangGraph is installed during the Docker image build; it needs no
LangSmith account. Neo4j and Chroma have distinct roles and both are used.

Source: [Aura setup](https://neo4j.com/docs/aura/getting-started/create-instance/).

## 5. Download the language model on EC2 and start the app

Use **compose.aws.free.yaml by itself** for these commands:

```bash
sudo docker compose -f compose.aws.free.yaml up -d ollama
sudo docker compose -f compose.aws.free.yaml exec ollama ollama pull qwen3:4b
sudo docker compose -f compose.aws.free.yaml up -d --build app
sudo docker compose -f compose.aws.free.yaml exec app python -m src.cli warmup
sudo docker compose -f compose.aws.free.yaml exec app python -m src.cli check --probe-model
sudo docker compose -f compose.aws.free.yaml ps
sudo docker compose -f compose.aws.free.yaml exec ollama ollama list
```

The Qwen model (~2.5 GB), the separate MiniLM embedding model, Python/Docker
dependencies and all processing are downloaded/run **on EC2**, not on the laptop.
`warmup` verifies the neural embedder; the readiness probe verifies Aura/Chroma
access and a tiny actual model response. They do not establish full answer quality.

Do not ingest the sample via CLI before your first demonstration if you want to
show parser/extraction work: ingest it in the UI with tracing enabled in step 7.
An already-ingested identical document is correctly skipped as a duplicate.

Sources: [Ollama model](https://ollama.com/library/qwen3:4b),
[Ollama concurrency controls](https://docs.ollama.com/faq).

## 6. Open the web app from your laptop

In a **second Windows PowerShell window on the laptop**:

```powershell
ssh -i "C:\path\to\your-key.pem" -N -L 8501:127.0.0.1:8501 ubuntu@YOUR_EC2_PUBLIC_IP
```

Leave that connection open. In the laptop browser visit **http://127.0.0.1:8501**.
That address forwards to the EC2 web app; model and database work remains on the
cloud services. This first classroom demo can be screen-shared with your teacher.

The supplied app uses private authentication mode behind loopback/SSH. To provide
your teacher an independent public URL later, configure HTTPS, team OIDC and the
email allowlist from `deployment_checklist.md` before exposing the app. Keep
Neo4j/Ollama ports private. An AWS security group is not an application login.

## 7. Demonstrate real data movement

You can show three complementary views without building another application:

| View | What it proves/displays |
| --- | --- |
| Main chat | The final answer with cited document/page evidence |
| Live pipeline view in the same app | Actual stage outputs as the current operation progresses |
| Neo4j Aura graph/query view | The relationships and records actually stored in the graph database |

In the app:

1. Select **Neo4j + Chroma**. Click **Connect workspace**.
2. Enable **Show live pipeline outputs**.
3. Upload a short supported document for the first time. The provided
   `demo_atlas.txt` is a suitable initial sample.
4. Expand **Parser** to show actual chunks, pages/sections and source filenames.
5. Expand **Extraction** for validated entities, relations and supporting quotes.
6. Expand **Graph** and **Storage/Indexing** for decisions, staged changes,
   confirmed commit/rollback and pending vector work.
7. Download this ingestion run as JSON before starting another operation: the
   inspector retains only the latest run.
8. Ask **Who manages Atlas?**. Show the query plan, retrieved evidence, proposed
   answer, critic review/retries and final cited answer. Export this question run.
9. Ask something the document does not contain to demonstrate abstention.

The **Offline demo** mode is scripted; it does not use the real model/database.
Large trace payloads are explicitly capped. A completed agent stage may include
its deterministic fallback, so inspect the displayed result and validation state.
See `LIVE_PIPELINE_VIEW.md` for output fields and limitations.

In Aura's query/graph tool, this project-specific query shows up to 50 projected
relationships in your configured namespace:

```cypher
MATCH (a:AMGEntity {graph_id: 'aws_memory_graph'})-[r:AMG_FACT]->
      (b:AMGEntity {graph_id: 'aws_memory_graph'})
RETURN a, r, b
LIMIT 50;
```

Inspect `r.relation_type`, `r.status`, and source-note references. The graph view
displays stored knowledge; the live pipeline view displays the processing journey.

## 8. Know where the data is saved

| Data | Persistent location |
| --- | --- |
| Chroma collection/vector records | Docker `app_data` volume, `/app/data/chroma` inside app |
| Downloaded Qwen weights | Docker `ollama_models` volume, `/root/.ollama` inside Ollama |
| MiniLM weights | Docker `embedding_cache` volume, `/home/app/.cache/chroma` inside app |
| Notes, facts, graph and retry-outbox state | Neo4j Aura Free instance |
| Latest processing trace | Streamlit session memory; export JSON to save it |

On this new EC2 setup, leave Docker's data directory on the **EBS-backed root
volume**, not instance-store storage. Named volumes retain data across container
recreation. EBS survives an instance stop/start; it is not guaranteed to survive
instance termination when Delete on Termination is selected. A named Docker
volume is persistence, not a backup.

Take coordinated backups with writes paused and verify recovery before relying
on the corpus. Keep original documents so they can be reingested. Do not run
`docker compose down -v` when you need the existing data.

Source: [EC2 instance lifecycle and storage](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html).

## 9. Stop EC2 when you finish a session

Optionally stop the app workload first, then use **EC2 -> Instance state -> Stop
instance**. Do not choose Terminate when you want to keep the VM.

```bash
sudo docker compose -f compose.aws.free.yaml stop
```

Stopping containers alone does not stop EC2 compute billing. Stopped-instance EBS
storage and retained IP resources can still consume credits. The app is offline
while EC2 is stopped. On the next session, start EC2, check its current public IP,
connect by SSH, then:

```bash
cd working_project
sudo docker compose -f compose.aws.free.yaml up -d
```

Reopen the tunnel with the current IP. You should not need to download the model
again if its EBS-backed volume is intact. Verify the previously ingested document
is still retrievable and its cited source is correct.

Sources: [stop/start behavior](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Stop_Start.html),
[public IPv4 pricing](https://aws.amazon.com/vpc/pricing/).

## 10. Diagnose the first trial before expanding

Run these on EC2 if a stage fails or processing is very slow:

```bash
sudo docker compose -f compose.aws.free.yaml logs --tail=80 app
sudo docker compose -f compose.aws.free.yaml logs --tail=80 ollama
sudo docker compose -f compose.aws.free.yaml exec ollama ollama ps
sudo docker stats --no-stream
free -h
df -h
```

Expected processing is CPU-only. If memory is insufficient, check the measured
usage before changing the model or context; shorter context can omit evidence.
Do not call a tiny readiness response an extraction/reasoning quality result.
The present Qwen3 model and full cloud stack still need live acceptance here.

This guide and compose configuration are prepared, not a claim that AWS resources
have been launched. No account change, plan upgrade, model download or cloud
deployment was performed while authoring it.
