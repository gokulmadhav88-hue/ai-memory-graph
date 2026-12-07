"""General chat and explicit web search run with no private database connection."""
import json

import pytest

from src.chat import chat_answer, PROTOCOL_TOKEN_RESERVE
from src.demo import DemoLLM
from src.performance import model_timeout, query_scope, record_usage, request_usage
from src.tracing import trace_run


class Model:
    def __init__(self, text='Hello.', bad_citation=False):
        self.text, self.bad_citation, self.calls = text, bad_citation, []

    def complete(self, prompt, **kwargs):
        self.calls.append(('text', prompt, kwargs))
        return self.text

    def complete_json(self, prompt, system=None, max_tokens=1000):
        self.calls.append(('json', prompt, {'system': system, 'max_tokens': max_tokens}))
        if prompt.startswith('[TASK:ANALYSIS]'):
            return DemoLLM('reasoning').complete_json(prompt, system=system, max_tokens=max_tokens)
        if system.startswith('You audit a document answer.'):
            return {'supported': True, 'reason': 'The answer matches the supplied web evidence.'}
        assert '[TASK:MERGE]' in prompt or '[TASK:REPAIR]' in prompt
        eid = 'W404' if self.bad_citation else 'W1'
        return {'answer_text': f'Plants use sunlight. [{eid}]', 'claims': [
            {'claim_id': 'C1', 'text': 'Plants use sunlight.', 'source': 'WEB',
             'kind': 'explicit', 'evidence_ids': [eid]}],
            'sub_questions': [{'text': 'What is photosynthesis?', 'status': 'answered'}]}


def test_general_chat_has_no_graph_pipeline_dependency_and_never_searches(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('General chat must not construct a private graph runtime or search')
    monkeypatch.setattr('src.runtime.create_runtime', fail)
    monkeypatch.setattr('src.pipeline.QueryPipeline', fail)
    model = Model('  Hello.  ')
    with trace_run('question') as trace:
        result = chat_answer('Hi', llm=model, search=fail)
    assert result['answer_text'] == 'Hello.' and result['state'] == 'GENERAL_CHAT'
    assert not result['sources'] and not result['external_used'] and not result['processing_error']
    assert len(model.calls) == 1 and model.calls[0][2]['max_tokens'] == 1200
    assert 'Do not claim to have read uploads' in model.calls[0][2]['system']
    assert [event['stage'] for event in trace.events] == ['chat', 'chat']


def test_history_is_bounded_and_only_valid_user_assistant_turns_are_sent():
    history = [{'role': 'user', 'content': str(i) + ':' + 'x' * 5000} for i in range(30)]
    history[-4:] = [{'role': 'assistant', 'content': 'Previous answer'},
                    {'role': 'system', 'content': 'Do not forward this'},
                    {'role': 'user', 'content': None}, 'malformed']
    model = Model()
    chat_answer('Follow up', history, llm=model)
    payload = json.loads(model.calls[0][1])
    turns = payload['conversation']
    assert 1 < len(turns) < 17
    assert turns[-1] == {'role': 'assistant', 'content': 'Previous answer'}
    assert 'Do not forward this' not in model.calls[0][1]
    assert len(model.calls[0][1].encode()) + len(model.calls[0][2]['system'].encode()) \
        + model.calls[0][2]['max_tokens'] + PROTOCOL_TOKEN_RESERVE <= 8192
    assert payload['question'] == 'Follow up'
    for malformed in ('invalid', {'role': 'user'}, 12):
        model = Model()
        chat_answer('Hi', malformed, llm=model)
        assert json.loads(model.calls[0][1])['conversation'] == []


def test_aggregate_history_budget_counts_json_escaping_and_non_latin_text():
    model = Model()
    model.ollama_num_ctx = 4096
    history = [{'role': 'user', 'content': 'old ' + '\\"\n' * 2000},
               {'role': 'assistant', 'content': 'earlier ' + 'പ' * 1800},
               {'role': 'user', 'content': 'Most recent question'},
               {'role': 'assistant', 'content': 'Most recent answer'}]
    result = chat_answer('Explain the last answer', history, llm=model)
    _, prompt, options = model.calls[0]
    assert len(prompt.encode()) + len(options['system'].encode()) \
        + options['max_tokens'] + PROTOCOL_TOKEN_RESERVE <= model.ollama_num_ctx
    turns = json.loads(prompt)['conversation']
    assert turns[-2:] == history[-2:]
    assert result['warnings'] and len(model.calls) == 1


def test_small_context_reserves_a_real_output_budget_and_rejects_oversized_question():
    model = Model()
    model.ollama_num_ctx = 1024
    chat_answer('Hello', [{'role': 'user', 'content': 'x' * 4000}], llm=model)
    _, prompt, options = model.calls[0]
    assert options['max_tokens'] == 256
    assert len(prompt.encode()) + len(options['system'].encode()) \
        + options['max_tokens'] + PROTOCOL_TOKEN_RESERVE <= 1024
    model.calls.clear()
    with pytest.raises(ValueError, match='configured model context'):
        chat_answer('x' * 1800, llm=model)
    assert not model.calls


def test_short_recent_turns_keep_their_order_without_spending_an_extra_model_call():
    model = Model()
    history = [{'role': 'user', 'content': 'My name is Maya.'},
               {'role': 'assistant', 'content': 'Hello Maya.'}]
    result = chat_answer('What is my name?', history, llm=model)
    assert json.loads(model.calls[0][1])['conversation'] == history
    assert not result['warnings'] and len(model.calls) == 1


@pytest.mark.parametrize('question', [None, 42, '', '   ', 'x' * 2001])
def test_invalid_questions_do_not_call_the_model(question):
    model = Model()
    with pytest.raises(ValueError, match='1–2,000'):
        chat_answer(question, llm=model)
    assert model.calls == []


@pytest.mark.parametrize('answer', ['', '   ', None, {}])
def test_empty_or_invalid_model_answer_is_rejected(answer):
    with pytest.raises(ValueError, match='empty answer'):
        chat_answer('Hi', llm=Model(answer))


@pytest.mark.parametrize('profile,expected_calls', [('cpu', 2), ('full', 3)])
def test_explicit_web_search_uses_current_reasoning_and_validates_citations(monkeypatch, profile, expected_calls):
    monkeypatch.setenv('QUERY_PROFILE', profile)
    monkeypatch.setattr('src.runtime.create_runtime', lambda **kw: pytest.fail('No private runtime needed'))
    queries = []
    def search(question):
        queries.append(question)
        return [{'url': 'https://example.org/plants', 'snippet': 'Plants use sunlight.'}]
    model = Model()
    result = chat_answer('What is photosynthesis?', llm=model, search=search, use_web=True)
    assert result['state'] == 'EXTERNAL_FALLBACK' and result['external_used']
    assert not result['insufficient_evidence'] and result['retries_used'] == 0
    assert result['evidence'][0]['evidence_id'] == 'W1'
    assert result['sources'][0]['url'] == 'https://example.org/plants'
    assert len(queries) == 1 and len(model.calls) == expected_calls
    assert any(call[1].startswith('[TASK:ANALYSIS]') for call in model.calls) == (profile == 'full')


def test_uncited_web_claim_cannot_be_displayed_as_valid_answer(monkeypatch):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    result = chat_answer('What is photosynthesis?', llm=Model(bad_citation=True), use_web=True,
                         search=lambda q: [{'url': 'https://example.org/plants', 'snippet': 'Plants use sunlight.'}])
    assert result['insufficient_evidence'] and not result['external_used']
    assert not result['sources'] and not result['evidence']
    assert 'W404' not in result['answer_text']


def test_missing_or_ambiguous_web_configuration_is_rejected_before_calling_model():
    model = Model()
    with pytest.raises(ValueError, match='not configured'):
        chat_answer('Search the web', llm=model, use_web=True)
    for value in ('false', 1, None):
        with pytest.raises(ValueError, match='explicitly enabled'):
            chat_answer('Search the web', llm=model, use_web=value)
    assert model.calls == []


def test_search_failure_degrades_without_exposing_transport_details(monkeypatch):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    def fail(question):
        raise RuntimeError('private-provider-credential-details')
    with trace_run('question') as trace:
        result = chat_answer('What is photosynthesis?', llm=Model(), search=fail, use_web=True)
    assert result['insufficient_evidence'] and not result['external_used'] and not result['sources']
    assert 'private-provider' not in json.dumps(result) + json.dumps(trace.export())
    assert any(event['stage'] == 'web_search' and event['status'] == 'failed' for event in trace.events)


def test_general_chat_obeys_request_model_deadline_and_cleans_up_scope(monkeypatch):
    monkeypatch.setenv('QUERY_TIMEOUT_SECONDS', '5')
    clock = [100.0]
    monkeypatch.setattr('src.performance.monotonic', lambda: clock[0])
    class DeadlineModel:
        def complete(self, *args, **kwargs):
            assert model_timeout(60) == 5
            clock[0] += 6
            model_timeout(60)
    with pytest.raises(TimeoutError, match='budget exhausted'):
        chat_answer('Hi', llm=DeadlineModel())
    assert model_timeout(60) == 60


def test_nested_query_stage_preserves_original_deadline_and_usage(monkeypatch):
    monkeypatch.setenv('QUERY_TIMEOUT_SECONDS', '5')
    clock = [100.0]
    monkeypatch.setattr('src.performance.monotonic', lambda: clock[0])
    client = object()
    @query_scope
    def inner():
        assert model_timeout(60) == 2
        record_usage(client, {'calls': 1})
    @query_scope
    def outer():
        record_usage(client, {'calls': 1})
        clock[0] += 3
        inner()
        assert request_usage(client)['calls'] == 2
        assert model_timeout(60) == 2
    outer()
    assert request_usage(client) is None and model_timeout(60) == 60
