"""Stage tracing checks use only the scripted demo and temporary JSON stores."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.pipeline import _reasoning_trace
from src.runtime import create_runtime
from src.tracing import emit, trace_run


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
def test_question_trace_preserves_answer_and_records_real_stage_outputs(monkeypatch, tmp_path, engine):
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('PIPELINE_ENGINE', engine)
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya.', encoding='utf-8')
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        assert runtime.ingestion.ingest_document(source)['status'] == 'ingested'
        expected = runtime.query.answer_question('Who manages Atlas?')
        with trace_run('question', metadata={'execution': 'scripted_test'}) as trace:
            actual = runtime.query.answer_question('Who manages Atlas?')
    for key in ('answer_text', 'sources', 'state', 'evidence', 'retries_used'):
        assert actual[key] == expected[key]
    completed = {event['stage']: event for event in trace.events if event['status'] == 'completed'}
    assert {'query', 'retrieval', 'reasoning', 'critic', 'answer'} <= completed.keys()
    assert completed['query']['payload']['output']['rewritten_query']
    assert completed['retrieval']['payload']['output']['chunks']
    assert completed['reasoning']['payload']['output']['answer_text'] == actual['answer_text']
    assert completed['critic']['payload']['output']['supported'] is True
    assert completed['answer']['payload']['output']['sources'] == actual['sources']
    assert completed['query']['payload']['model_call_not_guaranteed'] is True
    assert 'reasoning_steps' not in json.dumps(trace.export())


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
def test_question_trace_shows_bounded_empty_evidence_retries(monkeypatch, tmp_path, engine):
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('PIPELINE_ENGINE', engine)
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    with create_runtime(demo=True, data_path=tmp_path / 'empty') as runtime:
        with trace_run('question') as trace:
            response = runtime.query.answer_question('Who manages Atlas?')
    assert response['insufficient_evidence'] and response['retries_used'] == 2
    critics = [event for event in trace.events
               if event['stage'] == 'critic' and event['status'] == 'completed']
    retries = [event for event in trace.events
               if event['stage'] == 'retry' and event['status'] == 'completed']
    assert [event['attempt'] for event in critics] == [0, 1, 2]
    assert [event['attempt'] for event in retries] == [1, 2]


def test_reasoning_trace_is_an_explicit_public_artifact_projection():
    class Draft:
        answer_text = 'Maya [E1] manages Atlas.'
        reasoning_steps = ['Never export this internal field.']
        private_analysis = 'Never export this private field.'
        claims = []
    assert _reasoning_trace(Draft()) == {'answer_text': Draft.answer_text, 'claims': []}


def test_langgraph_propagates_trace_from_background_worker_to_nodes():
    graph_module = pytest.importorskip('langgraph.graph')
    builder = graph_module.StateGraph(dict)
    def node(state):
        emit('query', 'completed', {'output': 'real node result'})
        return {'result': 'finished'}
    builder.add_node('work', node)
    builder.add_edge(graph_module.START, 'work')
    builder.add_edge('work', graph_module.END)
    graph = builder.compile()
    def work():
        with trace_run('question') as trace:
            assert graph.invoke({})['result'] == 'finished'
        return trace.events
    with ThreadPoolExecutor(max_workers=1) as pool:
        events = pool.submit(work).result(timeout=10)
    assert any(event['stage'] == 'query' and event['payload']['output'] == 'real node result'
               for event in events)
