# Browser benchmark comparison

After signing in, use the sidebar **Benchmark comparison** button. The normal
chat stays simple; **Back to chat** returns to the same saved conversation.

The original saved bundle is **199 questions based on 19 session passages**. It
is not 200 passages and is a subset reproduction, not the full published-paper
benchmark. Passage and question files are hash-validated before use.

## Inspect and run

1. **Saved baseline** shows the original model's metric names and the fields
   `mean`, `std`, `median`, `min`, `max`, `count`. Download the saved baseline JSON
   when needed. These are existing measurements, not a new app run.
2. **Passages and questions** lets you choose the exact passage text or question.
   Saved reference answers and baseline predictions appear only when opened.
   They are evaluation data and are never passed to the answering pipeline.
3. **Compare results → Run same 199 questions** starts a fresh real-model run
   against those same passages/questions, with the same stored references.
   Web search stays disabled for the benchmark. This is a deliberate long-running
   action; a full CPU run can take hours.
4. Progress shows documents read and answers checkpointed. **Pause test** stops
   after the current item. **Resume saved run** continues the checkpoint, while
   **Run same 199 questions** starts a new comparison rather than silently
   returning a previously completed run.
5. Result tables compare the same completed non-adversarial questions. The
   original category-5 reference protocol has a known scoring issue, so its
   legacy overlap and abstention are reported separately.

The interface retains all original metric names. A field that was not measured
in the new run is **not computed**, not zero. F1 and exact match are always
available. The optional lexical scorer adds BLEU-1/2/3/4 and ROUGE-1/2/L when its
dependencies and tokenizer are installed. BERTScore, METEOR and SBERT fields may
remain uncomputed rather than triggering large model downloads on a small VM.
Raw JSON/CSV exports preserve metric names, references, predictions, citations,
errors, per-question latency, model use and stage timing where recorded.

## Persistence and isolation

Run records and benchmark storage namespaces are scoped to the signed-in owner.
The read-only benchmark passages can be shared, while one user's private chat
graph, Chroma data and benchmark results remain separate from another user's.
The test worker uses its own graph/vector namespace and does not write to the
normal document chat. Only one benchmark runs in the app process at a time;
chat model work is paused while it runs to avoid competing CPU/GPU requests.

Answers and failures are saved after each question. Closing the browser or SSH
does not stop the worker, but stopping the app or EC2 does. Reopen and resume
after restart. Three consecutive model errors stop the run instead of spending
hours repeating an unavailable service. Checkpoint, bundle and display failures
retain saved artifacts and show recoverable messages.

Download JSON, CSV, HTML or the complete result ZIP. Dev traces provide actual
parser and agent outputs. **Clear test data** deletes only that benchmark's graph
and vector scope; it preserves reports and the source bundle. Cleanup failures
remain retryable and never report that both stores were cleared prematurely.

## Installing the read-only bundle

Restore `manifest.json`, `cases.jsonl` and `documents/*.txt` together under
`data/benchmark_bundles/<bundle-id>/`, using the existing validated installer.
Do not re-create references from memory or add extra questions merely to label
the run “200”. The production app image must include the benchmark scoring
dependencies, or the interface explicitly labels unavailable metrics.

Local regression tests use scripted models/mocked providers. A scripted preview
does not establish model quality, AWS speed or an improvement over the baseline.
Those conclusions require a completed real run and comparison of matching fields.
