# Website upgrade

The testing login is **admin / admin**. Only this account is bootstrapped; no
public registration is enabled. SQLite stores salted password hashes, users,
workspaces, document metadata and conversations. Additional-user provisioning
and isolation are tested, but rollout remains a single testing account.

## Using the app

- **Chat** works without uploading files or connecting Neo4j. It uses model
  knowledge and makes one completion, without claiming live verification.
- **Documents** uses the current chat's private Neo4j graph and Chroma collection.
- **Web search** explicitly uses Tavily, cited evidence and critic validation,
  even without uploads. Set `ALLOW_WEB_SEARCH=1`, `WEB_SEARCH_PROVIDER=tavily`
  and a private `TAVILY_API_KEY`. Web evidence is never written to private memory.
- The sidebar shows files, tracked upload size and saved chats. File size excludes
  database/index overhead; it is not a physical disk quota measurement.
- **Dev** is off by default. Enable it before uploading or asking to record the
  real outputs. Choose upload or question, then choose a module. Parser chunks,
  extraction, graph changes, retrieved evidence, answer draft and critic decisions
  are available. Traces are bounded and label any truncation.
- Dev's graph view reads the selected Neo4j namespace, with drag/pan/zoom and
  properties. Two entity nodes can coexist with six total stored nodes because
  notes, memory, audit and state nodes also exist. The view separates these counts.
- Teacher presentation is removed. A sidebar button opens the separate benchmark
  screen, keeping its passages, scores and run controls out of the normal chat.

## Saved memory and deletion

Every chat has a stable workspace ID and storage namespace used for both
Neo4j `graph_id` and a separate Chroma collection. Ownership is checked before
access. Demo and real storage are separate. Sign in and select a saved chat to
restore its history and memory. **New chat** creates another independent graph.

Each document also has a file ID and provenance. Documents in the same chat may
share entity nodes. For completely disjoint file graphs, use a separate chat for
each file. Retrieval does not fan out across other saved chats.

**Delete memory** removes the selected graph scope, vector records, document
metadata and conversation. Partial failures retain a deletion marker and can be
retried; two databases cannot share an atomic transaction. Success rotates the
storage namespace to revoke stale tabs. Dev also supports individual file removal.

The old AWS shared namespace is kept intact and is not silently assigned to the
new admin. Re-upload test documents into an authenticated chat. Legacy migration
requires an explicit mapping. Back up the account database together with graph
and vector data: ownership mappings are needed to reopen saved graphs.

## Latency changes

General chat uses direct Python. Document workflows support `PIPELINE_ENGINE=auto`:
use direct Python on the CPU profile, otherwise LangGraph when installed, with
Python fallback if unavailable. Dev's Document workflow selector can override
this per session for comparison. Both engines call the same agents and validators.
LangGraph checkpoints/resume are not enabled by this change; saved user history
is managed independently by the account database.

Both direct and LangGraph engines retrieve one bounded candidate pool per
question. The first draft uses a small ranked evidence bundle. Reserve bundles
are prepared in memory while the critic runs; rejection expands cached evidence
without repeating graph retrieval or query planning. Dev response diagnostics
show `retrieval_stats` and stage timings.

Similarity and proximity measure relevance, not known error rates. Critic checks
remain enabled. Retries cannot discover evidence outside the initial bounded
pool. CPU model generation can still dominate latency. Live AWS speed and answer
quality remain unmeasured until the disconnected deployment is restored.

## Hardware estimates

Starting estimates for a small corpus and one or two requests, not measured
capacity guarantees:

| Setup | Suggested starting hardware |
| --- | --- |
| Hosted model API + Aura | 2–4 vCPU, 8 GB RAM, 40–80 GB persistent SSD; no GPU |
| Local quantized 7–8B model | 8 CPU cores, 32 GB RAM, 12–16 GB GPU VRAM, 100 GB SSD |
| Local quantized 14B model, two slots | 8+ CPU cores, 32–64 GB RAM, 24 GB GPU VRAM, 100+ GB SSD |
| Several resident models or larger models | Size from weights + context cache; consider 48 GB+ VRAM or multiple GPUs |

Qwen3 14B Q4_K_M is a 9.3 GB weight download, before context cache and overhead
([model details](https://ollama.com/library/qwen3:14b)). Ollama parallel slots
multiply context-memory demand. After measuring free memory, try
`OLLAMA_NUM_PARALLEL=2`, `OLLAMA_MAX_LOADED_MODELS=1` and an 8192-token context.
One model can serve several agent roles; five agents do not require five copies.
The answer must precede its critic, so those dependent calls remain sequential.
See [Ollama concurrency](https://docs.ollama.com/faq#how-does-ollama-handle-concurrent-requests).

AWS `g6.2xlarge` provides one L4 GPU with 24 GB GPU memory, 8 vCPUs and 32 GiB RAM
([AWS specs](https://aws.amazon.com/ec2/instance-types/g6/)). It is a candidate for
the 14B trial, subject to region, quota and price checks. GPU runtime/passthrough
must be configured; the current compose uses CPU inference. No GPU was provisioned.

## GitHub, deployment and checks

Use GitHub as source of truth: edit/test → commit/push → review → deploy that
commit to AWS. EC2 edits do not automatically update GitHub. Credentials, uploads,
SQLite and graph/vector data must stay out of the public repository.

See [independent deployment](INDEPENDENT_DEPLOYMENT.md) for HTTPS, background
operation and restart after reboot. Live DNS, TLS, reboot recovery and AWS model
performance still need checking when AWS reconnects.

Local regression command:

```powershell
python -m pytest verification -q --basetemp=.pytest-temp-verification
```

Local tests use scripted models and mocked external services; they do not prove
real model quality or live Neo4j/Chroma/AWS integration performance.
