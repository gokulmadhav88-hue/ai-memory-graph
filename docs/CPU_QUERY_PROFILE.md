# CPU query profile

Optional mitigation for observed multi-minute Qwen3 4B responses on 2-vCPU EC2.
No measured cloud speed improvement is claimed until a new question trace is checked.

`QUERY_PROFILE=cpu` retains query planning, retrieval, answer generation, critic,
and citation validation. It replaces the separate model question-analysis call
with the existing basic profile using the original question and planner rewrite.
The skipped analysis is disclosed in draft warnings. Question-type, ambiguity and
subquestion analysis is less detailed; compare complex questions before relying on it.
Planner/answer/critic output caps become 256/1000/192 tokens (full: 400/2000/600).
The answer prompt requests compact structured output without discarding conflicts,
missing information or grounding checks. Truncated/invalid output remains a failure,
not an accepted answer. The model and stored documents are unchanged.

The helper preserves the configured retrieval retry count. It now sets
`QUERY_TIMEOUT_SECONDS=300`, bounding the native Ollama model-processing time
budget shared by a question. Database/search work can add bounded overhead.
Format repair calls remain bounded by existing client/reasoning limits.
No interactive response time is guaranteed. See OPTIMIZATION_AND_BENCHMARK.md
for the complete current update, external search and baseline comparison.

## Update the already running EC2 app

From Windows PowerShell upload the small patch (do not run this in Ubuntu):

```powershell
scp -i "$env:USERPROFILE\.ssh\graphbot-key.pem" "D:\Project\ai-memory-graph-main (1)\output\progress\AI_Memory_Graph_CPU_Update.zip" ubuntu@16.16.121.245:~/
```

Then inside the connected Ubuntu terminal:

```bash
cd ~/working_project
sudo docker compose -f compose.aws.free.yaml stop app
unzip -o ~/AI_Memory_Graph_CPU_Update.zip -d ~/working_project
python3 tools/apply_cpu_profile.py
sudo docker compose -f compose.aws.free.yaml config --quiet
sudo docker compose -f compose.aws.free.yaml up -d --build app
sudo docker compose -f compose.aws.free.yaml exec app python -m src.cli check --probe-model
```

Stopping app interrupts any active question and clears browser-session chat history.
The patch contains no .env, models, or database files. Neo4j/Chroma volumes remain.
The helper preserves the existing model and connection settings, saving a private
`.env.before-cpu-profile` first. Reconnect the browser workspace and ask the same
question once, with tracing on. Export that question run and compare stage times,
citations, critic outcome and correct answers. Also test an unsupported question.

To roll back profile settings, set `QUERY_PROFILE=full` and
`QUERY_TIMEOUT_SECONDS=0` in .env, then recreate app with the same compose up command.
Full defaults remain active if QUERY_PROFILE is absent.

## Optional model comparison (run on EC2 only)

Keep Qwen3 4B for the first comparison, changing only the query profile. If still
too slow, pull `qwen3:1.7b`, set `LLM_MODEL=qwen3:1.7b` in .env and recreate app.
Check agent-specific model overrides before expecting all agents to switch.
Run the same supported, unsupported, and conflicting-evidence questions again.
Smaller models may be faster but can reduce structured-output reliability and accuracy.
Changing the chat LLM does not require re-embedding Chroma. Keep the embedder unchanged.

## Scripted verification

2026-10-29: the updated combined suite passed 520 checks with 4 existing skips;
real LangGraph orchestration was available for these scripted tests. Follow-up
storage-tool checks are recorded in optimized-final-tests.xml. Fixtures verify
three calls instead of four, smaller budgets, cited answers, critic rejection,
web fallback, request-scoped usage and timeout behavior. No local model or cloud
benchmark ran.
