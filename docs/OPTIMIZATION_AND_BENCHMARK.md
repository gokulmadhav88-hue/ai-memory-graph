# Optimization, debugging and baseline comparison

2026-10-29. All code changes are prepared locally. Cloud speed, live web search,
and Qwen2.5 3B quality still need verification on AWS. No new local model ran.

## Preserved requirements

Keep extraction, graph memory, query planning, retrieval, reasoning and critic.
LangGraph coordinates the query stages; dependencies constrain parallelism.
Use one shared workspace for this prototype. Different topics can form separate
connected components in one graph. Automatic private-user isolation is not implemented.
Preserve provenance and strict citation/critic checks. Future audio/video remains a roadmap item.

## Implemented changes

- Opt-in QUERY_PROFILE=cpu: planner cap 256, answer cap 1000, critic cap 192.
  Uses a basic question profile instead of a second model analysis call after planning.
  All six agents remain. CPU extraction requests a concise context and exact copied quotes.
- CPU helper now preserves the configured retrieval retry count. It sets a 300-second
  native Ollama model-processing budget per question. This is not a hard deadline
  for every database/search operation; network calls can add bounded overhead.
- Per-model-call trace events include agent/model, token counts, elapsed time and
  Ollama load/prompt/generation durations. No prompts, secrets or hidden thinking are added.
- Model usage accounting follows request context across LangGraph workers rather
  than disappearing from thread-local counters. Concurrent requests have separate counters.
- Web search now reaches both pipeline implementations, critic validation, source
  links and live traces. A complete web-backed answer no longer triggers retries
  solely because internal graph evidence was insufficient.
- Optional OLLAMA_EXTRACTION_SCHEMA=1 adds a native JSON grammar for extraction.
  This addresses field-type failures seen in earlier Qwen2.5 diagnostics, but exact
  quote and semantic validation remain necessary. It is off by default pending a cloud trial.
- A model-free storage tool can read back Neo4j and Chroma, show stored vectors'
  dimensions and sample matching note IDs, or clear one explicitly named workspace.

The CPU profile can reduce complex question analysis and shorter budgets can cause
safe failures on long outputs. Measure answer coverage alongside latency. Do not
report a measured speedup until before/after cloud traces exist.

## Deploy while controlling AWS credits

Keep EC2 stopped while reviewing. Start it only for the next test window. Check its
new public IP and update the SSH My IP rule as needed. In Windows PowerShell upload
AI_Memory_Graph_Optimization_Update.zip (replace PUBLIC_IP):

```powershell
scp -i "$env:USERPROFILE\.ssh\graphbot-key.pem" "D:\Project\ai-memory-graph-main (1)\output\progress\AI_Memory_Graph_Optimization_Update.zip" ubuntu@PUBLIC_IP:~/
```

Then in the connected Ubuntu terminal, preferably inside tmux:

```bash
cd ~/working_project
sudo docker compose -f compose.aws.free.yaml stop app
unzip -o ~/AI_Memory_Graph_Optimization_Update.zip -d ~/working_project
python3 tools/apply_cpu_profile.py
sudo docker compose -f compose.aws.free.yaml config --quiet
sudo docker compose -f compose.aws.free.yaml up -d --build app
sudo docker compose -f compose.aws.free.yaml exec app python -m src.cli check --probe-model
```

The patch contains source/docs/tests only. It excludes .env, private keys, models,
runtime data and volumes. The helper saves .env.before-cpu-profile with mode 600
and preserves existing database credentials, model selection and retries. Keep
Qwen3 4B for the first before/after measurement. Reconnect the browser, enable
tracing, ask the same supported question and export its question JSON. Test an
unsupported question and a conflicting-evidence document too. Record failures.

To revert the profile, set QUERY_PROFILE=full and QUERY_TIMEOUT_SECONDS=0 in .env
and recreate app. This retains the new routing/diagnostic fixes. Restoring older
source requires the previous source archive; backups of cloud data are separate.

## External web questions: optional free-plan provider setup

graphbot-key.pem logs into AWS; it is not a search API key. Create/sign into
https://app.tavily.com and copy the API key from its dashboard privately. Current
Tavily pricing offers 1,000 free credits/month without a card. Stay on the free
plan; do not enable pay-as-you-go for this walkthrough. Set a monthly limit if
offered. Basic searches use the provider's credit allowance, separate from AWS.

In the VM's .env, set ALLOW_WEB_SEARCH=1, WEB_SEARCH_PROVIDER=tavily, and
TAVILY_API_KEY to the real private key. Recreate app with compose up -d app.
Enable 'Use web sources when needed' per question in the UI. Queries may contain
names/details from the question and go to the search service. Source passages
are not supplied as search context; existing query sanitization/leak checks remain.
Web results are cited and shown separately; they are not auto-ingested into the
private graph/vector stores. Missing keys fail configuration clearly. Provider
failures preserve internal-only answers/abstention. Never paste API keys into chat.

Sources: https://www.tavily.com/pricing and
https://docs.tavily.com/documentation/api-reference/endpoint/search .

## Verify or clear stored test data without LLM inference

Stop app first for reset. Run the tool through a one-off container, with no Ollama
dependency started. This requires the updated app image and a running EC2 VM:

```bash
sudo docker compose -f compose.aws.free.yaml run --rm --no-deps app python tools/workspace_storage.py inspect --workspace aws_memory_graph
```

The user's requested test reset can be performed with the same command replacing
inspect with reset. It deletes only that Neo4j namespace and matching Chroma
collection. Both scopes must match the explicit workspace argument. Cross-store
reset is not atomic; if either operation fails, keep app stopped and rerun reset.
Do not clear only visible entities: AMGState also contains authoritative state.
No deletion has been performed by preparing this tool.

## Baseline evidence and fair comparison

The screenshot matches D:/project-base paper/A-mem/results_test.json:
199 questions, Qwen2.5 3B, F1 25.9005%, BLEU-1 21.0541%, ROUGE-L 26.8686%,
exact match 8.5427% (17/199). results_repeat.json has F1 27.3164%, BLEU-1
21.5720%, ROUGE-L 27.7812% and the same exact-match count. Preserve both runs.
These are sample 0 from 10 LoCoMo conversations, not the paper's full benchmark.

The prepared bundle contains the same 199 questions, 419 original turns across
19 session documents, references separated from ingestion and source SHA256s.
There are 10 pilot questions (2 per category) and 189 held-out questions. Freeze
code/config after the pilot before held-out evaluation. A full all-199 result
also includes pilot cases and must be labelled accordingly.

Critical protocol issue: the local category-5 routine offers 'Not mentioned in the
conversation' and the adversarial_answer as randomized choices, but scores overlap
against adversarial_answer. These 47 questions must not be presented as corrected
adversarial accuracy. Report legacy overlap for reproducibility, non-adversarial
scores for the other 152 questions, and unsupported-question abstention separately.
New generative answers and old randomized-choice prompts differ; a strict matched
claim requires rerunning both implementations under an agreed corrected protocol.
Do not tune toward incorrect reference answers merely to increase F1.

F1/EM reproduce the local baseline definitions (set tokens, punctuation handling).
--lexical adds identical NLTK BLEU-1 and stemmed rouge-score ROUGE-L. Missing
tokenizer data raises an error; it is not silently scored zero. Semantic metrics
are not implemented in this harness and must not be claimed as measured.
Only inline E/F/W citation markers are removed before scoring, never answer words.
Errors stay in the denominator. Shorter generative answers versus verbose cited
answers remain a protocol consideration. Web search is forced off during this test.

## Cloud benchmark sequence (after optimization checks pass)

The web app now also offers the full workflow through prominent buttons, with
fast scripted preview, bundle upload, cloud processing, progress and pause/resume.
See WEB_BENCHMARK.md. The commands below remain a headless alternative.

Upload AI_Memory_Graph_Benchmark_Bundle.zip to the VM, then extract from the project
folder (the archive already contains the benchmark/ prefix):

```bash
cd ~/working_project
unzip ~/AI_Memory_Graph_Benchmark_Bundle.zip
```

Download qwen2.5:3b on EC2 with the existing Ollama compose exec/pull command.
Set LLM_MODEL=qwen2.5:3b, verify no QUERY/REASONING/CRITIC/EXTRACTION/GRAPH_MODEL
overrides differ, and recreate app. Preserve 4B files for rollback. Stop app during
headless evaluation to avoid competing requests. Leave Ollama running.

The runner uses a separate amg_bench_* graph and collection, never aws_memory_graph.
Run the model-free corpus preparation locally only once; model phases below run
on EC2. Example commands after the bundle is extracted:

```bash
sudo docker compose -f compose.aws.free.yaml run --rm --no-deps -v "$PWD/benchmark:/app/benchmark:ro" app python -m eval.locomo_benchmark ingest benchmark --expected-model qwen2.5:3b
sudo docker compose -f compose.aws.free.yaml run --rm --no-deps -v "$PWD/benchmark:/app/benchmark:ro" app python -m eval.locomo_benchmark ask benchmark --split pilot --checkpoint data/evaluation/qwen25_pilot.json
sudo docker compose -f compose.aws.free.yaml run --rm --no-deps app python -m eval.locomo_benchmark report data/evaluation/qwen25_pilot.json
```

Ingestion of all 19 sessions may itself be slow; do not start a full benchmark
until a small functional/latency trial passes. Successful documents are skipped
on resume. Failed/incomplete ingestion blocks question evaluation. Checkpoints
preserve each question and reject mixed model/code/profile settings. To run heldout
or all, use that split and a new checkpoint path. Record model artifact digests,
retrieval settings, source hashes, profile and timeout in the output.

For BLEU/ROUGE support, build the supplied optional image on EC2:

```bash
sudo docker build -t working_project-eval -f Dockerfile.eval .
sudo docker compose -f compose.aws.free.yaml -f compose.eval.yaml run --rm --no-deps app python -m eval.locomo_benchmark ask benchmark --split pilot --lexical --checkpoint data/evaluation/qwen25_pilot_lexical.json
```

This installs requirements-eval.txt and NLTK punkt/punkt_tab data on cloud disk.
Core F1/EM need no extra libraries. The evaluation image is prepared but has not
been built or exercised on EC2. Keep a distinct checkpoint for lexical scoring.
CPU mode is optional; use the same declared configuration for repeat runs. Keep
latency, citation support, abstention, extraction failures and per-category quality
beside overlap scores. Better results are a target, not an achieved claim.

## Current verification

520 passed, 4 skipped, 13 warnings against clean source, including original
regressions and new verification with real LangGraph orchestration plus scripted
models/mock HTTP. Skips are the existing optional fixture/OCR/live-Neo4j cases.
No cloud rebenchmark, live Tavily call, private-user isolation, or model-quality
improvement is established by these checks.
