import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest

from src.llm_client import LLMClient, LLMError
from src.performance import query_scope
from src.tracing import trace_run


def test_native_timings_and_request_usage_cross_worker_threads(monkeypatch):
    monkeypatch.delenv('LLM_FAKE', raising=False)
    monkeypatch.setenv('QUERY_TIMEOUT_SECONDS', '30')
    payload = {'message': {'content': '{"ready":true}'}, 'prompt_eval_count': 10,
               'eval_count': 5, 'load_duration': 1000000000, 'eval_duration': 2000000000}
    monkeypatch.setattr('src.llm_client.request.urlopen',
                        lambda *a, **k: io.BytesIO(json.dumps(payload).encode()))
    client = LLMClient(provider='ollama', model='qwen3:4b', agent='reasoning')
    @query_scope
    def work():
        assert client.usage()['calls'] == 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(copy_context().run, client.complete_json, 'Return ready').result()
        return client.usage()
    with trace_run('question') as trace:
        usage = work()
    assert usage['calls'] == 1 and usage['input_tokens'] == 10 and usage['output_tokens'] == 5
    complete = [e for e in trace.events if e['stage'] == 'model_call' and e['status'] == 'completed']
    assert complete[0]['payload']['ollama_seconds']['eval_duration'] == 2
    assert complete[0]['payload']['agent'] == 'reasoning'
    assert 'Return ready' not in json.dumps(trace.export())
    assert work()['calls'] == 1  # next request begins with fresh counters


def test_expired_question_budget_prevents_new_model_request(monkeypatch):
    monkeypatch.delenv('LLM_FAKE', raising=False)
    monkeypatch.setenv('QUERY_TIMEOUT_SECONDS', '30')
    clock = [0]
    monkeypatch.setattr('src.performance.monotonic', lambda: clock[0])
    monkeypatch.setattr('src.llm_client.request.urlopen', lambda *a, **k: pytest.fail('Budget expired'))
    client = LLMClient(provider='ollama', model='qwen3:4b')
    @query_scope
    def work():
        clock[0] = 31
        with pytest.raises(LLMError):
            client.complete_json('Return ready')
    work()


def test_extraction_schema_is_opt_in_and_preserves_field_types(monkeypatch):
    monkeypatch.delenv('LLM_FAKE', raising=False)
    monkeypatch.setenv('OLLAMA_EXTRACTION_SCHEMA', '1')
    captured = []
    def send(req, timeout):
        captured.append(json.loads(req.data))
        return io.BytesIO(b'{"message":{"content":"{}"}}')
    monkeypatch.setattr('src.llm_client.request.urlopen', send)
    client = LLMClient(provider='ollama', model='qwen2.5:3b', agent='extraction')
    assert client.complete_json('Extract facts') == {}
    schema = captured[0]['format']
    assert schema['properties']['context']['type'] == 'string'
    assert schema['properties']['relations']['items']['properties']['event_time']['type'] == ['string', 'null']
