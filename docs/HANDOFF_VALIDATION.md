# Handoff verification scope

The live pipeline inspector was added on 29 October 2026. Its focused scripted
verification passed **19 inspector checks**, covering capture limits/redaction, actual
Streamlit ingestion/chat/export, staging/commit/rollback, query parity/retries and
LangGraph worker-context propagation. No models, downloads or cloud calls were
used in these checks. See `LIVE_PIPELINE_VIEW.md`. The 467 regression checks and
10 earlier handoff checks below were recorded before the inspector addition and
were rerun with it: the current focused suite is **29 passed, 0 skipped**. The
original 467-case regression count remains historical and was not rerun for this addition.

The original test suite remains in `../ai-memory-graph-main/tests`. Its per-module
results and limitations are documented in the accompanying progress PDF and
`../output/progress/` evidence. Do not treat scripted clients as a live LLM test.

`verification/test_handoff.py` checks the additions in this clean folder:

- Native Ollama request formatting, JSON mode, disabled thinking/streaming,
  context budget, timeout, and token accounting using a mocked HTTP transport.
- Bounded network retries, non-retryable model errors, truncation handling,
  and invalid context/engine configuration.
- LangGraph cited answer parity with the original direct engine, replacement
  behavior, bounded insufficient-evidence retries, and actual compiled stage nodes.

## Future revalidation on the cloud VM

The results below are historical; no rerun is required on the laptop. Any future
verification, model download or inference runs on the cloud VM over SSH. The
laptop is only an SSH/SCP/browser client. If later revalidation is requested,
enable `INSTALL_LANGGRAPH=true` and `PIPELINE_ENGINE=langgraph` in the VM's `.env`
and use the chosen stack's image. For the Aura option, run on the VM:

```bash
sudo docker compose -f compose.ollama.aura.yaml up -d --build app
sudo docker compose -f compose.ollama.aura.yaml exec app python -m pytest verification -q
```

For the all-in-one option, replace `compose.ollama.aura.yaml` with
`compose.ollama.yaml`. These focused checks mock Ollama HTTP; a passing run still
does not establish live model quality or a real Neo4j connection.

LangGraph checks are skipped if the optional dependency is absent. The verification
report must distinguish a full pass from a run with skips. The base dependency lock
reproduces the original environment; the optional LangGraph top-level pin is separate.
The graph was verified with LangGraph 1.2.18, langchain-core 1.7.1,
langgraph-checkpoint 4.3.1, langgraph-prebuilt 1.1.1 and langgraph-sdk 0.4.10.
Its transitive dependencies are not fully locked; future upgrade verification
belongs on the VM.

Handoff run on 28 October 2026: **10 passed, 0 skipped**. The optional graph was
actually executed, while Ollama HTTP was mocked in these checks. The run used a
workspace-local pytest base directory because the managed Windows environment
denied atomic file replacement in its default temporary directory. Evidence is
`../output/progress/evidence/handoff-tests.xml` and `handoff-tests.txt`.
Compose YAML parsed successfully and its service URLs, four named volumes and
loopback-only published ports were checked. This static check is not a Docker build.
The standalone Aura configuration also passed a static check: app/Ollama only,
required Aura URI/password from environment, three persistent volumes and loopback
ports. An actual Aura connection and cloud deployment remain unverified.

Live readiness still requires the model installed on the cloud VM, actual Neo4j
credentials/service, the VM's embedding download, one ingestion with no pending indexing, a correct cited
answer, no-answer behavior, replacement, and restart/reopen checks. A ready:true
model probe does not establish extraction/reasoning accuracy. Docker build and cloud
deployment are separate gates. Audio/video parsing remains future work.

Archived real-model diagnostics from **28 October 2026** used already-installed
alternative models locally and are explicitly separate from these mocked tests.
The selected `qwen3:4b` model and default MiniLM embeddings remained incomplete;
their downloads were stopped. Qwen3 live validation, neural embeddings, live Neo4j
and cloud acceptance remain pending. This history is not an instruction to resume
laptop downloads or model processing.
