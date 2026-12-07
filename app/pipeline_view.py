"""Render actual bounded stage outputs; model work stays on the deployment host.

The worker only enqueues snapshots. Streamlit is called exclusively by the app's
script thread, including when LangGraph executes nodes on its own worker threads.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
import json

from src.tracing import trace_run


LABELS = {
    'parser': 'Document parser', 'extraction': 'Extraction agent',
    'graph': 'Graph memory agent', 'storage': 'Graph commit / vector index',
    'indexing': 'Vector indexing', 'query': 'Query planner',
    'retrieval': 'Graph + vector retrieval', 'reasoning': 'Answer draft',
    'critic': 'Critic review', 'retry': 'Evidence bundle retry', 'answer': 'Final answer',
    'web_search': 'External web search', 'model_call': 'Model call diagnostics',
}
PALETTE = {
    'started': ('#dbeafe', '#1e3a8a', 'Running'),
    'completed': ('#dcfce7', '#14532d', 'Complete'),
    'failed': ('#fee2e2', '#7f1d1d', 'Failed'),
    'skipped': ('#f1f5f9', '#334155', 'Skipped'),
    'pending': ('#f1f5f9', '#334155', 'Waiting'),
    'not_run': ('#f1f5f9', '#334155', 'Not run'),
    'partial': ('#fef3c7', '#78350f', 'Some items failed'),
}


def flow_dot(kind, events, run_status=None):
    """Use fixed node labels; source/model text is never inserted into DOT."""
    stages = (['parser', 'extraction', 'graph', 'storage', 'indexing'] if kind == 'ingestion'
              else ['query', 'retrieval', 'reasoning', 'web_search', 'critic', 'answer'])
    statuses = {}
    per_item = {}
    for event in events:
        if event.get('stage') in stages:
            statuses[event['stage']] = event.get('status', 'pending')
            if kind == 'ingestion':
                key = json.dumps(event.get('item'), sort_keys=True)
                per_item.setdefault(event['stage'], {})[key] = event.get('status', 'pending')
    for stage, items in per_item.items():
        values = list(items.values())
        if 'failed' in values:
            statuses[stage] = 'partial' if any(v in ('completed', 'skipped') for v in values) else 'failed'
    if run_status == 'failed':
        for stage in stages:
            if statuses.get(stage) == 'started':
                statuses[stage] = 'failed'
    if run_status in ('completed', 'failed', 'skipped'):
        for stage in stages:
            statuses.setdefault(stage, 'not_run')
    lines = ['digraph pipeline {', 'graph [rankdir=LR, bgcolor="transparent"];',
             'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11];',
             'edge [color="#64748b"];']
    for stage in stages:
        fill, text, label = PALETTE.get(statuses.get(stage, 'pending'), PALETTE['pending'])
        lines.append(f'"{stage}" [label="{LABELS[stage]}\\n{label}", fillcolor="{fill}", fontcolor="{text}"];')
    for left, right in zip(stages, stages[1:]):
        lines.append(f'"{left}" -> "{right}";')
    if kind != 'ingestion':
        lines.append('"critic" -> "retrieval" [label="up to 2 retries", style=dashed, constraint=false];')
    lines.append('}')
    return '\n'.join(lines)


def show_trace(st, trace, *, live=False, include_download=True):
    events = trace.get('events', [])
    metadata = trace.get('metadata') or {}
    demo = metadata.get('mode') == 'scripted_demo'
    st.subheader('Developer inspector')
    st.caption('SCRIPTED DEMO - no real model' if demo else
               'Actual recorded stage outputs. Select a module to inspect its result.')
    if trace.get('status'):
        st.caption(f"Run status: {trace['status']}")
    if events:
        latest = events[-1]
        label = LABELS.get(latest.get('stage'), latest.get('stage', 'Pipeline'))
        st.caption(f"{label}: {latest.get('status', '')} · {latest.get('elapsed_seconds', 0):.2f}s since start")
    if live:
        # Avoid replacing controls during each model token/stage event. Recorded
        # payloads remain available after the operation, behind the module picker.
        return
    if trace.get('dropped_events') or trace.get('truncated'):
        st.caption('The display/export is capped; some content or events were omitted. '
                   'Truncation markers identify the limit.')
    stages = list(dict.fromkeys(event.get('stage', 'unknown') for event in events))
    if not stages:
        st.caption('No stage output has been recorded for this run.')
        return
    selected = st.selectbox('Module', stages, index=None, placeholder='Select a module to inspect',
                            format_func=lambda value: LABELS.get(value, value),
                            key=f"trace-module-{trace.get('run_id', 'latest')}")
    selected_events = [event for event in events if event.get('stage') == selected]
    for index, event in enumerate(selected_events):
        title = f"{LABELS.get(selected, selected)} - {event.get('status', '')}"
        if event.get('attempt') is not None:
            title += f" - attempt {event['attempt'] + 1}"
        if event.get('item') is not None:
            title += f" - {event['item']}"
        with st.expander(title, expanded=len(selected_events) == 1 or index == len(selected_events) - 1):
            st.json(event.get('payload'))
    if include_download:
        st.download_button('Download this run as JSON',
                           json.dumps(trace, ensure_ascii=False, indent=2),
                           file_name='pipeline-run.json', mime='application/json',
                           key=f"trace-download-{trace.get('run_id', 'latest')}")


def run_with_trace(st, placeholder, kind, metadata, operation):
    """Run one operation; collect in workers, render only on the app script thread."""
    queue = Queue(maxsize=128)
    events = []
    export = None

    def enqueue(event):
        # Recorder caps the event count; this queue is also bounded and callbacks
        # are best effort so an unavailable view cannot interrupt a document commit.
        try:
            queue.put_nowait(('event', event))
        except Exception:
            pass

    def worker():
        recorder = None
        try:
            with trace_run(kind, on_event=enqueue, metadata=metadata) as recorder:
                result = operation()
            # A failed upload returns a report rather than raising. Reflect its
            # actual outcome without treating legitimate no-answer responses as errors.
            if kind == 'ingestion' and isinstance(result, dict):
                if result.get('status') == 'failed':
                    recorder.finish('failed')
                elif result.get('status') == 'skipped_duplicate':
                    recorder.finish('skipped')
            return result
        finally:
            if recorder is not None:
                queue.put(('export', recorder.export()))

    def render(snapshot, *, live):
        # UI errors are observational and must not turn a committed operation
        # into an error. The final JSON remains available in session state.
        try:
            placeholder.empty()
            with placeholder.container():
                show_trace(st, snapshot, live=live, include_download=False)
        except Exception:
            pass

    render({'kind': kind, 'metadata': metadata, 'events': []}, live=True)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='pipeline-view') as executor:
        future = executor.submit(worker)
        while not future.done() or not queue.empty():
            try:
                type_, data = queue.get(timeout=0.1)
            except Empty:
                continue
            if type_ == 'export':
                export = data
            else:
                events.append(data)
                render({'kind': kind, 'metadata': metadata, 'events': events}, live=True)
        if export is not None:
            st.session_state['last_pipeline_trace'] = export
            render(export, live=False)
        # Rethrow the actual processing failure for the existing UI handler.
        return future.result()
