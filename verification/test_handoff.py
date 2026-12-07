"""Focused verification of handoff additions; historical tests remain in the source project."""
import io
import json
from urllib.error import HTTPError, URLError

import pytest

from src.llm_client import LLMClient, LLMError
from src.runtime import create_runtime


def ollama_client(monkeypatch, **kwargs):
    monkeypatch.delenv('LLM_FAKE', raising=False)
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
    return LLMClient(provider='ollama', model='qwen3:4b', **kwargs)


def test_ollama_native_json_request_and_usage(monkeypatch):
    calls = []
    def send(req, timeout):
        calls.append((req, timeout))
        return io.BytesIO(json.dumps({'message': {'content': '{"ready":true}'},
                                     'prompt_eval_count': 12, 'eval_count': 4}).encode())
    monkeypatch.setattr('src.llm_client.request.urlopen', send)
    with ollama_client(monkeypatch, timeout=123) as client:
        assert client.complete_json('Return JSON', system='You return JSON') == {'ready': True}
        assert client.usage()['input_tokens'] == 12
        assert client.usage()['output_tokens'] == 4
    payload = json.loads(calls[0][0].data)
    assert calls[0][0].full_url == 'http://127.0.0.1:11434/api/chat'
    assert calls[0][1] == 123
    assert payload['format'] == 'json' and payload['think'] is False and payload['stream'] is False
    assert payload['options']['num_ctx'] == 8192
    assert payload['messages'][0]['role'] == 'system'


def test_ollama_transport_retry_is_bounded(monkeypatch):
    calls = []
    def send(*args, **kwargs):
        calls.append(1)
        raise URLError('sensitive internal server details')
    monkeypatch.setattr('src.llm_client.request.urlopen', send)
    with ollama_client(monkeypatch, max_retries=1) as client:
        with pytest.raises(LLMError) as exc:
            client.complete('hello')
    assert len(calls) == 2
    assert 'sensitive' not in str(exc.value)


def test_ollama_bad_model_fails_without_transport_retry(monkeypatch):
    calls = []
    def send(req, **kwargs):
        calls.append(1)
        raise HTTPError(req.full_url, 404, 'missing model', {}, None)
    monkeypatch.setattr('src.llm_client.request.urlopen', send)
    with ollama_client(monkeypatch) as client:
        with pytest.raises(LLMError, match='HTTP 404'):
            client.complete('hello')
    assert len(calls) == 1


def test_ollama_truncated_response_fails(monkeypatch):
    monkeypatch.setattr('src.llm_client.request.urlopen', lambda *a, **k: io.BytesIO(
        b'{"message":{"content":"{}"},"done_reason":"length"}'))
    with ollama_client(monkeypatch) as client:
        with pytest.raises(LLMError, match='token limit'):
            client.complete_json('Return JSON')


@pytest.mark.parametrize('value', ['abc', '100', '999999'])
def test_ollama_rejects_bad_context(monkeypatch, value):
    monkeypatch.setenv('OLLAMA_NUM_CTX', value)
    with pytest.raises(LLMError, match='OLLAMA_NUM_CTX'):
        ollama_client(monkeypatch)


def test_engine_rejects_typos(monkeypatch, tmp_path):
    monkeypatch.setenv('PIPELINE_ENGINE', 'langgrahp')
    with pytest.raises(ValueError, match='PIPELINE_ENGINE'):
        create_runtime(demo=True, data_path=tmp_path)


def test_langgraph_cited_answer_and_replacement_match_direct(monkeypatch, tmp_path):
    pytest.importorskip('langgraph.graph')
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya.', encoding='utf-8')
    results = []
    for engine in ('direct', 'langgraph'):
        monkeypatch.setenv('PIPELINE_ENGINE', engine)
        with create_runtime(demo=True, data_path=tmp_path / engine) as runtime:
            assert runtime.ingestion.ingest_document(source)['status'] == 'ingested'
            result = runtime.query.answer_question('Who manages Atlas?')
            assert not result['insufficient_evidence'] and result['sources']
            results.append({k: result[k] for k in ('answer_text', 'sources', 'state', 'retries_used')})
            changed = tmp_path / 'changed' / 'atlas.txt'
            changed.parent.mkdir(exist_ok=True)
            changed.write_text('Atlas is managed by Arun.', encoding='utf-8')
            assert runtime.ingestion.ingest_document(changed)['status'] == 'failed'
            assert runtime.ingestion.ingest_document(changed, replace=True)['status'] == 'replaced'
            result = runtime.query.answer_question('Who manages Atlas?')
            assert 'Arun' in result['answer_text'] and 'Maya' not in result['answer_text']
    assert results[0] == results[1]


def test_langgraph_empty_corpus_terminates_and_exposes_stage_graph(monkeypatch, tmp_path):
    pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('PIPELINE_ENGINE', 'langgraph')
    with create_runtime(demo=True, data_path=tmp_path) as runtime:
        nodes = runtime.query.graph.get_graph().nodes
        assert {'plan', 'retrieve', 'reason', 'critic', 'retry', 'finalize'} <= set(nodes)
        result = runtime.query.answer_question('Who manages Atlas?')
        assert result['insufficient_evidence'] and result['retries_used'] == 2
        assert result['sources'] == [] and result['confidence'] == 0
