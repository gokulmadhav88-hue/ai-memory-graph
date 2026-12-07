# Show the real run to your teacher

The app now includes an optional **Show live pipeline outputs** control. It is a
runtime inspector: it observes the same functions and results used by the answer,
with no additional LLM calls. The model, parser, databases and inspection work run
on the cloud VM; your laptop displays the browser interface.

## How to use it after cloud deployment

1. Deploy the updated clean folder using `CLOUD_DEPLOYMENT.md`. For an existing VM,
   replace the app source and rebuild/recreate its app container using the same
   compose file and existing named volumes. Keep the VM's private `.env`.
2. Open the cloud interface through the SSH tunnel. Select **Neo4j + Chroma** and
   connect the workspace so the configured real model and stores are used.
3. Turn on **Show live pipeline outputs** in the sidebar. Use a document whose
   content you can display to your teacher.
4. Upload/ingest a small document. The diagram changes status as stages run.
   Expand completed stages to inspect the actual recorded outputs.
5. Ask a question. Watch planning, retrieval, answer drafting, critic review,
   any retry, and the final response. Each retry has an attempt number.
6. Use **Download this run as JSON** to preserve the latest run for your teacher,
   or **Clear pipeline view** to remove it from the session view.

For a VM using Aura, rebuild the app after replacing source:

```bash
sudo docker compose -f compose.ollama.aura.yaml up -d --build app
```

For the all-in-one VM, use `compose.ollama.yaml` instead. Run the command on the
VM only. It reuses the existing data volumes; do not remove volumes or overwrite
the private `.env`. There is no need to pull the model again if its volume exists.

## What each stage shows

| Stage | Actual application output |
| --- | --- |
| Parser | Parsed chunk text, chunk number, source filename, page, section, content type, OCR flag |
| Extraction | Validated note with title/summary, entities, relations, supporting source quotes and provenance; validation errors when it fails |
| Graph memory | Validated add/merge/retain/update decision, affected entity/edge/memory IDs, staged graph records |
| Storage | Confirmed graph-store commit, restored snapshot on rollback, partial-ingestion state |
| Vector indexing | Indexing errors and pending upsert/cleanup counts, labelled workspace-wide |
| Query planner | Rewritten question, target entities and selected retrieval route |
| Retrieval | Retrieved passages and graph facts, scores/evidence IDs and source-note references |
| Answer drafting | Structured proposed answer, claims, citations, conflicts and missing information |
| Critic | Supported/rejected decision, feedback, refined query and retry information |
| Final answer | The accepted cited response, or an insufficient-evidence result |

Drafts are provisional. A graph decision is labelled staged until the storage
commit succeeds. A completed stage means its application function returned: some
agents can fall back to deterministic behavior, so it does not by itself prove a
model call occurred. Rejected model output is represented by the real validation
error; it is not presented as accepted knowledge.

The **Offline demo** remains explicitly labelled **SCRIPTED DEMO**. It is useful
for checking the interface but cannot prove real-model quality, neural embedding
quality, or a live Neo4j connection.

## Display/export limits

The latest run is retained in the browser session's server state, with at most
120 events and about 300 KiB of event data. Individual text and sequence previews
are also capped. Explicit truncation/omission markers appear when a limit is hit.
This is a teaching/debugging view, not a permanent complete audit log.

It captures declared application outputs rather than hidden model thinking,
system prompts, environment variables or credentials. Obvious credential fields
are redacted, but uploaded document content is deliberately visible. Use suitable
sample material when screen-sharing or exporting.

## What LangGraph means here

**LangGraph** coordinates a workflow using nodes (processing steps), edges
(which step comes next) and shared state (the information passed between them).
Its conditional edges can send a rejected answer back to retrieval for another
attempt. The optional query graph in this project is:

```text
Query plan -> Retrieval -> Answer draft -> Critic -> Final answer
                ^                           |
                +------ bounded retry ------+
```

The ingestion graph keeps the existing transaction-aware ingestion operation
inside one node; the inspector shows the parser/extraction/graph/indexing stages
within that operation. Both the direct engine and optional LangGraph engine
support the view. LangGraph coordinates execution, Neo4j stores relationships,
Chroma searches semantic vectors, and Ollama runs the language model.

The inspector consumes bounded application events, with a background worker
performing processing and the app script thread updating the view. It shows each
stage's result when that stage finishes; it does not stream token-by-token text.

Official references: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview),
[state/update streaming](https://docs.langchain.com/oss/python/langgraph/streaming).

## Verification scope

Nineteen inspector checks passed on 29 October 2026, including the actual
clean Streamlit app, parser/extraction/graph/index trace outputs, rollback,
bounded retries, redaction/size caps, direct/LangGraph answer parity and recorder
propagation into LangGraph worker threads. These checks make no real model or
cloud calls. Selected-model and live cloud/database acceptance are still required.
Together with the ten earlier integration checks, the current focused suite is
**29 passed, 0 skipped**. Evidence: `../output/progress/evidence/handoff-with-live-view.xml` in the outer
workspace accompanying the handoff. The original 467-test regression result is
historical evidence from before this inspector addition.
