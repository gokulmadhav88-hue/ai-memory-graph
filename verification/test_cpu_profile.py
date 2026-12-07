"""CPU profile verification uses scripted clients only, never local models."""
import pytest

from src.demo import DemoLLM
from src.runtime import create_runtime
from src.reasoning.reasoning_agent import ReasoningConfig
from src.performance import cpu_query_mode


class Recorder:
    def __init__(self, agent, calls, reject=False):
        self.agent, self.calls, self.reject = agent, calls, reject
        self.client = DemoLLM(agent)

    def complete_json(self, prompt, system=None, max_tokens=1000):
        self.calls.append((self.agent, prompt, max_tokens))
        if self.agent == 'critic' and self.reject:
            return {'supported': False, 'reason': 'Unsupported by evidence.'}
        return self.client.complete_json(prompt, system=system, max_tokens=max_tokens)


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
@pytest.mark.parametrize('profile,expected_calls', [('full', 4), ('cpu', 1)])
def test_cited_answer_and_model_call_budget(monkeypatch, tmp_path, engine, profile, expected_calls):
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('QUERY_PROFILE', profile)
    monkeypatch.setenv('PIPELINE_ENGINE', engine)
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya.', encoding='utf-8')
    calls = []
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        runtime.ingestion.ingest_document(source)
        for agent, attr in [('query', 'query_llm'), ('reasoning', 'reasoning_llm'), ('critic', 'critic_llm')]:
            setattr(runtime.query, attr, Recorder(agent, calls))
        response = runtime.query.answer_question('Who manages Atlas?')
    assert not response['insufficient_evidence']
    assert 'Maya' in response['answer_text'] and response['sources']
    assert len(calls) == expected_calls
    if profile == 'cpu':
        assert not any(p.startswith('[TASK:ANALYSIS]') for _, p, _ in calls)
        assert [budget for _, _, budget in calls] == [256]
        assert any('source-checked graph path' in warning for warning in response['warnings'])


def test_cpu_critic_still_blocks_rejected_answer(monkeypatch, tmp_path):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya.', encoding='utf-8')
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        runtime.ingestion.ingest_document(source)
        runtime.query.critic_llm = Recorder('critic', [], reject=True)
        runtime.query.max_retries = 0
        response = runtime.query.answer_question('Explain who manages Atlas.')
    assert response['insufficient_evidence']
    assert response['answer_text'] != 'Atlas is managed by Maya.'
    assert not response['sources']


def test_default_and_invalid_profile(monkeypatch):
    monkeypatch.delenv('QUERY_PROFILE', raising=False)
    assert ReasoningConfig.from_environment().analyze_question
    monkeypatch.setenv('QUERY_PROFILE', 'typo')
    with pytest.raises(ValueError, match='QUERY_PROFILE'):
        cpu_query_mode()
