"""External routes use scripted answers and mock search, never live services."""
import io
import json
from urllib.error import HTTPError

import pytest

from src.runtime import create_runtime
from src.demo import DemoLLM
from src.web_search import configured_search


class WebAnswer:
    def __init__(self, bad_citation=False):
        self.bad_citation = bad_citation

    def complete_json(self, prompt, system=None, max_tokens=1000):
        assert '[TASK:MERGE]' in prompt or '[TASK:REPAIR]' in prompt
        eid = 'W404' if self.bad_citation else 'W1'
        return {'answer_text': f'External web sources: Plants use sunlight. [{eid}]',
                'claims': [{'claim_id': 'C1', 'text': 'Plants use sunlight.',
                            'source': 'WEB', 'kind': 'explicit', 'evidence_ids': [eid]}],
                'sub_questions': [{'text': 'What is photosynthesis?', 'status': 'answered'}]}


@pytest.fixture
def cpu_env(monkeypatch):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
def test_web_answer_is_cited_complete_and_not_written_to_graph(monkeypatch, tmp_path, cpu_env, engine):
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('PIPELINE_ENGINE', engine)
    queries = []
    def search(q):
        queries.append(q)
        return [{'url': 'https://example.org/plants', 'snippet': 'Plants use sunlight.'}]
    with create_runtime(demo=True, data_path=tmp_path) as runtime:
        runtime.query.allow_external = True
        runtime.query.search = search
        runtime.query.reasoning_llm = WebAnswer()
        response = runtime.query.answer_question('What is photosynthesis?', allow_external=True)
        assert not runtime.graph_store.notes and not runtime.graph_store.nodes
    assert response['external_used'] and response['state'] == 'EXTERNAL_FALLBACK'
    assert not response['insufficient_evidence'] and response['retries_used'] == 0
    assert len(queries) == 1
    assert response['sources'][0]['url'] == 'https://example.org/plants'
    assert response['evidence'][0]['evidence_id'] == 'W1'


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
def test_user_can_disable_search_and_cannot_enable_unconfigured_search(monkeypatch, tmp_path, cpu_env, engine):
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('PIPELINE_ENGINE', engine)
    with create_runtime(demo=True, data_path=tmp_path) as runtime:
        runtime.query.search = lambda q: pytest.fail('Search must not be called')
        runtime.query.max_retries = 0
        result = runtime.query.answer_question('What is photosynthesis?', allow_external=True)
        assert result['insufficient_evidence'] and not result['external_used']
        runtime.query.allow_external = True
        result = runtime.query.answer_question('What is photosynthesis?', allow_external=False)
        assert result['insufficient_evidence'] and not result['external_used']


def test_invalid_web_citation_is_not_accepted(tmp_path, cpu_env):
    with create_runtime(demo=True, data_path=tmp_path) as runtime:
        runtime.query.allow_external = True
        runtime.query.max_retries = 0
        runtime.query.reasoning_llm = WebAnswer(bad_citation=True)
        runtime.query.search = lambda q: [{'url': 'https://example.org', 'snippet': 'Plants use sunlight.'}]
        result = runtime.query.answer_question('What is photosynthesis?')
    assert result['insufficient_evidence'] and not result['sources']


def test_search_failure_does_not_expose_provider_exception(tmp_path, cpu_env):
    def fail(q):
        raise RuntimeError('sensitive-provider-error')
    with create_runtime(demo=True, data_path=tmp_path) as runtime:
        runtime.query.allow_external, runtime.query.search = True, fail
        runtime.query.max_retries = 0
        result = runtime.query.answer_question('What is photosynthesis?')
    assert result['insufficient_evidence']
    assert 'sensitive-provider-error' not in json.dumps(result)


def test_supported_internal_question_does_not_search(tmp_path, cpu_env):
    doc = tmp_path / 'atlas.txt'
    doc.write_text('Atlas is managed by Maya.', encoding='utf-8')
    with create_runtime(demo=True, data_path=tmp_path / 'data') as runtime:
        runtime.ingestion.ingest_document(doc)
        runtime.query.allow_external = True
        runtime.query.search = lambda q: pytest.fail('Internal answer should avoid web search')
        result = runtime.query.answer_question('Who manages Atlas?')
    assert not result['external_used'] and not result['insufficient_evidence']


def test_tavily_request_has_bounds_and_keeps_key_out_of_body(monkeypatch):
    monkeypatch.setenv('WEB_SEARCH_PROVIDER', 'tavily')
    monkeypatch.setenv('TAVILY_API_KEY', 'test-key')
    calls = []
    def send(req, timeout):
        calls.append((req, timeout))
        return io.BytesIO(json.dumps({'results': [
            {'url': 'https://example.org/a', 'content': 'Plants use sunlight.', 'title': 'Plants'},
            {'url': 'javascript:alert(1)', 'content': 'bad link'},
            {'url': 'https://user:pass@example.org', 'content': 'credentials'},
        ]}).encode())
    monkeypatch.setattr('src.web_search.request.urlopen', send)
    assert len(configured_search()('photosynthesis')) == 1
    req, timeout = calls[0]
    body = json.loads(req.data)
    assert req.full_url == 'https://api.tavily.com/search' and timeout == 20
    assert body['max_results'] == 3 and body['search_depth'] == 'basic'
    assert not body['include_raw_content'] and 'test-key' not in req.data.decode()


def test_tavily_missing_key_and_transport_error_are_safe(monkeypatch):
    monkeypatch.setenv('WEB_SEARCH_PROVIDER', 'tavily')
    monkeypatch.delenv('TAVILY_API_KEY', raising=False)
    with pytest.raises(ValueError, match='TAVILY_API_KEY'):
        configured_search()
    monkeypatch.setenv('TAVILY_API_KEY', 'test-key')
    def fail(*a, **kw):
        raise HTTPError('https://api.tavily.com/search', 401, 'sensitive-value', {}, None)
    monkeypatch.setattr('src.web_search.request.urlopen', fail)
    with pytest.raises(RuntimeError) as exc:
        configured_search()('hello')
    assert 'sensitive-value' not in str(exc.value)
