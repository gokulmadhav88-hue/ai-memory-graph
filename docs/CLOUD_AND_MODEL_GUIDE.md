# Cloud deployment, Ollama model and orchestration decision

Verified against official provider documentation on **28 October 2026**. Prices are advertised public list prices, not account-specific quotes. No cloud account, paid resource or deployment was created in this research.

Execution instructions updated **29 October 2026**: all model installation,
downloads, embeddings, inference and application storage belong on the cloud VM.
The laptop is used only for SSH, SCP uploads and the browser. The commands in this
guide are future VM instructions; the historical evidence below is kept separately.

## Recommendation

**Try Oracle Cloud Always Free Ampere A1 first for a zero-cost small classroom deployment.** Run one application process and one self-hosted Ollama model on its ARM Linux VM. Persist Chroma and the embedding cache on the VM's disk. Use **Neo4j AuraDB Free** for graph storage to save VM memory, or a private Neo4j Community container on the VM for an all-in-one proof of concept. Measure actual cloud CPU document-to-answer latency before depending on it for a presentation.

The official Oracle allowance currently reads **2 OCPUs / 12 GB RAM**, with **200 GB total block storage** shared across boot/data volumes. It is **not the old 4 OCPU / 24 GB advice** found in older guides. Free capacity is limited to the account's home region, and instances can be unavailable or reclaimed when idle. Confirm the Always Free label and tenancy quotas before launch. [Oracle resource limits](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

If a free instance cannot be obtained, use a **CPU VPS with at least 16 GB RAM** for one small shared workspace. This RAM target is an engineering recommendation for sharing memory between Ollama, the Python app, Chroma and Neo4j, not an official Qwen minimum or a performance guarantee. A 24 GB plan gives more room. A GPU is useful for speed but is not required to run the selected quantized model. Keep one app process and serialize costly ingestion/query work initially.

## Options and actual cost qualifications

| Option | Verified offer | Fit and limitation |
| --- | --- | --- |
| Oracle Always Free A1 | $0 within 2 OCPU / 12 GB and free storage quotas | Best free candidate; CPU only. Capacity, idle reclamation, ARM dependency builds and limited RAM are real constraints. |
| Hetzner CX43, Germany/Finland | EUR 15.99/month + EUR 0.50/month for primary IPv4 = **EUR 16.49/month before VAT** | Conditional paid alternative. The official cloud page currently marks Cost-Optimized offerings unavailable; do not promise immediate provisioning. Confirm current console specs, availability and price before purchase. |
| OVHcloud US VPS-4, advertised 2027 range | **Starting at USD 23.37/month**, 8 vCores / 24 GB RAM / 200 GB NVMe | More memory for an all-in-one CPU demonstration. This is a US storefront starting price; term, taxes, country eligibility, location and checkout stock can change the bill. No claim of a month-to-month $23.37 contract is made. |
| Contabo Cloud VPS 8 | Official catalog shows 8 shared vCPU / 24 GB / 300 GB SSD; storefront advertises EUR 11.20/month effective first-24-month rate, crossed standard EUR 14 | Budget comparison only. **The EUR 11.20 is a 24-month subscription offer**, not a one-month budget. Taxes/location/setup/add-ons and actual renewal checkout must be checked. Not the first choice for a short student trial commitment. |
| Neo4j AuraDB Free | Free graph service, 200,000 nodes / 400,000 relationships | Graph storage only; it does not host Ollama, Chroma or the app. Back up project data and inspect current pause/retention rules. |
| Render Free | 750 free instance-hours/workspace/month; idle service sleeps after 15 minutes | No persistent disk on free web service; unsuitable for durable local Chroma/Neo4j/model files. Could host only a front end backed by separate services after redesign. |
| Hugging Face Spaces | CPU Basic is shown as $0/hour, but current docs say creating a new compute Space requires a paid plan | Default local disk is ephemeral. ZeroGPU dynamically allocates GPUs to Gradio functions and has quota/compatibility limits; it is not a drop-in always-on Streamlit + Ollama + databases host. |

Pricing sources: [Hetzner official price adjustment](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/), [Hetzner IPv4 pricing](https://docs.hetzner.com/cloud/servers/overview/), [Hetzner availability page](https://www.hetzner.com/cloud/), [OVH US VPS catalog](https://us.ovhcloud.com/vps/), [Contabo specifications](https://docs.contabo.com/docs/servers-hosting/vps/), [Contabo promotion and term](https://contabo.com/en-us/vps/), [Aura quotas](https://neo4j.com/docs/aura/quotas-and-limits/), [Render Free limits](https://render.com/docs/free), [Spaces hardware and compute eligibility](https://huggingface.co/docs/hub/spaces-gpus), [Spaces storage](https://huggingface.co/docs/hub/spaces-storage), [ZeroGPU compatibility](https://huggingface.co/docs/hub/spaces-zerogpu).

For a one-month classroom demo, choose Oracle if available; otherwise obtain a month-to-month checkout quote for an available 16-24 GB VPS. Do not choose a multi-year promotion just because its effective monthly amount is lower. Paid budgets above exclude any optional domain, external backup, tax/currency conversion, extra storage or traffic overages. No currency conversion into INR is quoted because exchange rates and card fees vary.

Oracle signup generally requires a phone number and payment card; Oracle says the card is not charged unless the account is upgraded. Its $300 / 30-day trial is separate from Always Free. [Oracle signup and trial rules](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier.htm)

## Deployment layout to prepare

```text
Teacher/team browser
  -> HTTPS proxy or private SSH tunnel
  -> Streamlit app (one process)
       -> self-hosted Ollama, private :11434
       -> Chroma PersistentClient, data/chroma on persistent disk
       -> all-MiniLM-L6-v2 embedding function and persisted cache on the VM
       -> Neo4j Community private :7687 OR Aura via neo4j+s
```

The project already embeds Chroma inside Python; a separate Chroma server is not required for the current one-process deployment. Persist graph data, Chroma files, embedding cache, model weights and vector retry/outbox state. A Docker named volume is persistent across container recreation, but deleting its VM or volume still loses it. Take coordinated backups while writes are paused and verify restoration. Keep Neo4j/Ollama ports private. The existing project targets a private shared team workspace; its allowlisted team accounts share documents, and separate public-user data isolation has not been implemented.

Deployment checks all run on the VM: build the image on the chosen CPU architecture; warm the embedding model; connect graph storage; pull the Ollama model; test ingest -> retrieve -> reason -> critic -> cited answer; restart the app/storage; verify the same document remains retrievable; check a deliberately missing fact causes abstention; test team sign-in before exposing the interface. The private cloud teacher demonstration can use an SSH tunnel before a domain/OIDC configuration is purchased or published.

## Selected model: qwen3:4b on self-hosted Ollama

Use **qwen3:4b** as a practical initial real-model baseline, not as a claim of best model quality. The Ollama tag currently identifies **4.02 billion parameters**, **Q4_K_M** quantization, approximately **2.5 GB** download, digest prefix **359d7dd4bcda** and **Apache 2.0** license. Model download size is not total runtime RAM/VRAM. [Exact Ollama tag](https://ollama.com/library/qwen3:4b) and [original Qwen model card](https://huggingface.co/Qwen/Qwen3-4B).

Use the same model for query planning, extraction, graph decisions, reasoning and critique at first. These are five roles calling one loaded model; they do not require five copies of the weights. The existing Chroma embedding model is separate: retain all-MiniLM-L6-v2 for the initial baseline. If embeddings change, use a new collection and reingest.

Follow the [cloud VM walkthrough](../../working_project/docs/CLOUD_DEPLOYMENT.md)
to prepare Docker and credentials on the VM. For the preferred Aura graph option,
run the following **inside the VM's SSH session**, from `working_project`:

```bash
sudo docker compose -f compose.ollama.aura.yaml up -d ollama
sudo docker compose -f compose.ollama.aura.yaml exec ollama ollama pull qwen3:4b
sudo docker compose -f compose.ollama.aura.yaml exec ollama ollama show qwen3:4b
sudo docker compose -f compose.ollama.aura.yaml up -d --build app
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli warmup
sudo docker compose -f compose.ollama.aura.yaml exec app python -m src.cli check --probe-model
```

For the all-in-one VM option use `compose.ollama.yaml` and start its Neo4j service
as directed in the walkthrough. Use one stack at a time. The VM's Ollama container
stores the language-model weights; the VM's app/cache volumes hold Chroma and its
separate embedding weights. The laptop needs no model or Python environment.

A small direct API smoke test, also **on the VM**, can be run after the pull:

```bash
curl --fail-with-body --show-error --silent --max-time 180 \
  http://127.0.0.1:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3:4b","stream":false,"think":false,"format":"json","options":{"temperature":0,"num_ctx":4096},"messages":[{"role":"system","content":"Return JSON only with the key manager. Use only the supplied fact."},{"role":"user","content":"Fact: Mira manages Atlas. Who manages Atlas?"}]}'
sudo docker compose -f compose.ollama.aura.yaml exec ollama ollama ps
```

The loopback API address above is the cloud VM's published port because the command
runs over SSH there. It is not a laptop inference endpoint. The expected result is
a JSON object identifying Mira. Begin at 4096 context for this small smoke test;
8192 can accommodate longer project prompts if VM memory allows. The full pipeline
may need smaller retrieval budgets or a larger VM; this prompt does not prove its
quality. Open the app through the documented SSH tunnel from the laptop browser.

API integration must set `stream:false` because the API streams by default, use `message.content`, request JSON and validate each role's schema and evidence afterward. `think:false` requests no thinking output on supporting models. Recent Ollama versions expose supported thinking controls through `/api/show`. JSON formatting does not establish that facts/citations are correct. Native self-hosted Ollama is intended here: **Ollama's managed cloud currently does not support structured outputs**. [Chat endpoint](https://docs.ollama.com/api/chat), [thinking controls](https://docs.ollama.com/capabilities/thinking), [structured output contract](https://docs.ollama.com/capabilities/structured-outputs), [context and CPU/GPU inspection](https://docs.ollama.com/faq).

The clean working-code package documents `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen3:4b`,
its private container API address and context settings. Its native client is
implemented, while Qwen3 live acceptance is pending. Follow the cloud-only
[Ollama setup](../../working_project/docs/OLLAMA_SETUP.md). A successful tiny model
probe, all five roles, persistent Chroma and full Neo4j-backed document-to-answer
acceptance are distinct levels of evidence.

### Historical diagnostics from 28 October 2026

The original preparation attempted local Qwen3 and MiniLM downloads. The Qwen3
pull first failed with a TLS handshake error; its retry reached roughly 17 MB / 1%
and was stopped. The MiniLM archive also remained incomplete after bounded
timeouts, at about 9.2 MB, and its process was stopped. **The selected qwen3:4b
model was configured but was not fully downloaded or live validated.** Both future
downloads and all future model processing must happen directly on the cloud VM.
These historical network failures do not establish the VM's download performance.

Already-installed alternative models were used for limited local diagnostics on
that date. The archived `output/progress/evidence/ollama_live_smoke.json` and its
referenced reports record a partial Llama 3 document/cited-answer result and other
schema failures. The diagnostics used real Chroma with deterministic hash test
embeddings and JSON MemoryStore, not default neural embeddings or live Neo4j.
They are not cloud deployment, a Qwen3 quality benchmark, or instructions to run
models on the laptop. Qwen2.5:3b and Llama 3 have their own model licenses; they are
not Apache-licensed substitutes for the selected Qwen3 model. The
[Windows runtime reference](https://docs.ollama.com/windows) consulted in the
historical research is retained only as an environment reference.

## LangGraph: the agent connector discussed

The likely intended term is **LangGraph**. It connects parser and agent functions through explicit state, nodes, edges and conditional retry routes. It is an orchestration framework, separate from Neo4j (stored relationships) and Chroma (semantic vector search). Current Python Graph API uses `StateGraph`, `START`, `END`, `add_node`, `add_edge`, `add_conditional_edges`, `compile()` and `invoke()`. It can be used without LangChain and does not require paying for LangSmith hosting. [Official overview](https://docs.langchain.com/oss/python/langgraph/overview) and [Graph API quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart).

The clean package includes optional compiled LangGraph query stages: plan ->
retrieve -> reason -> critique -> answer, with bounded re-retrieval. Its ingestion
graph wraps the existing parse/extract/graph/commit/index sequence in a single
transactional node to preserve replacement and outbox behavior. Historical focused
tests executed LangGraph 1.2.18 on 28 October 2026; this does not establish a hosted
deployment. Enable `INSTALL_LANGGRAPH=true` and `PIPELINE_ENGINE=langgraph` in the
VM's `.env` before its Docker build if that engine is desired. No laptop package
installation is part of this workflow.

## Audio/video extension later

Keep the current normalized document/chunk contract and add media readers later. Audio should produce timestamped transcript segments, optional speaker labels, language and source-file IDs. Video adds audio transcription plus selected-frame OCR/captions, frame timestamps and video-source IDs. These outputs then enter the existing cleaning/chunking/extraction path. Add source time ranges to citations so a teacher can jump to the supporting recording. Transcription, diarization, frame sampling and video understanding are future work, not capabilities established by the present document parser tests. Evaluate transcription errors and unsupported visual claims independently before enabling them.
