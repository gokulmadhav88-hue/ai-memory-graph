"""Small in-process checks for opt-in tracing; no model or database connection."""
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

import pytest

from src.tracing import TraceRecorder, emit, is_tracing, trace_run


def test_trace_disabled_is_noop():
    assert not is_tracing()
    assert emit('parser', 'completed', {'chunks': []}) is False


def test_stage_snapshot_is_detached_and_export_is_json_data():
    class State(Enum):
        READY = 'ready'

    @dataclass
    class Output:
        text: str
        state: State
        created_at: datetime

    original = {'rows': [{'value': 1}], 'output': Output('source', State.READY,
                datetime(2026, 10, 29, tzinfo=timezone.utc))}
    with trace_run('ingestion') as trace:
        emit('parser', 'completed', original, item=0)
        original['rows'][0]['value'] = 99
    result = trace.export()
    assert result['events'][0]['payload']['rows'][0]['value'] == 1
    assert result['events'][0]['payload']['output']['state'] == 'ready'
    assert result['events'][0]['payload']['output']['created_at'].endswith('+00:00')
    assert result['run_id'] and result['status'] == 'completed'
    result['events'].clear()
    assert len(trace.events) == 1


def test_redaction_and_callback_cannot_mutate_recorded_data():
    def observer(event):
        event['payload']['answer'] = 'changed'
        raise RuntimeError('broken viewer')

    with trace_run('query', on_event=observer) as trace:
        emit('reasoning', 'completed', {'answer': 'supported', 'api_key': 'secret value',
                                      'thinking': 'hidden', 'input_tokens': 4})
    payload = trace.events[0]['payload']
    assert payload == {'answer': 'supported', 'api_key': '[redacted]',
                       'thinking': '[redacted]', 'input_tokens': 4}
    assert trace.export()['observer_errors'] == 1


def test_bounds_are_explicit_and_do_not_keep_growing():
    trace = TraceRecorder('query', max_events=2)
    trace.record('query', 'completed', {'text': 'x' * 5000})
    trace.record('retrieval', 'completed', {})
    assert trace.record('critic', 'completed', {}) is False
    assert len(trace.events) == 2
    assert trace.export()['truncated'] is True
    assert trace.export()['dropped_events'] == 1
    assert trace.events[0]['truncation_reasons'] == ['text over 4000 characters']
    byte_limited = TraceRecorder('query', max_bytes=1024)
    assert byte_limited.record('reasoning', 'completed', {'text': 'x' * 3000}) is False
    assert not byte_limited.events and byte_limited.dropped_events == 1


def test_nested_traces_restore_request_context():
    with trace_run('outer') as outer:
        emit('parser', 'started')
        with trace_run('inner') as inner:
            emit('query', 'completed')
        emit('parser', 'completed')
    assert [e['stage'] for e in outer.events] == ['parser', 'parser']
    assert [e['stage'] for e in inner.events] == ['query']
    assert not is_tracing()


def test_failed_operation_keeps_original_exception():
    with pytest.raises(ValueError, match='original operation'):
        with trace_run('query') as trace:
            emit('query', 'started')
            raise ValueError('original operation')
    assert trace.export()['status'] == 'failed'
    assert not is_tracing()


def test_explicit_context_copy_can_emit_from_worker():
    with trace_run('query') as trace:
        context = copy_context()
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(context.run, emit, 'retrieval', 'completed', {'hits': 1}).result()
    assert trace.events[0]['stage'] == 'retrieval'
