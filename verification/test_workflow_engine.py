"""Automatic and per-session orchestration choices do not require live stores."""
import pytest

from src import runtime


def test_auto_cpu_uses_python_without_importing_langgraph(monkeypatch):
    monkeypatch.delenv('PIPELINE_ENGINE', raising=False)
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    monkeypatch.setattr(runtime, '_langgraph_available', lambda: pytest.fail('CPU auto should avoid graph imports'))
    assert runtime.resolve_workflow_engine() == 'direct'


@pytest.mark.parametrize('installed,expected', [(True, 'langgraph'), (False, 'direct')])
def test_auto_full_uses_langgraph_when_available(monkeypatch, installed, expected):
    monkeypatch.setenv('PIPELINE_ENGINE', 'auto')
    monkeypatch.setenv('QUERY_PROFILE', 'full')
    monkeypatch.setattr(runtime, '_langgraph_available', lambda: installed)
    assert runtime.resolve_workflow_engine() == expected


def test_explicit_session_override_preserves_environment(monkeypatch):
    monkeypatch.setenv('PIPELINE_ENGINE', 'langgraph')
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    assert runtime.resolve_workflow_engine('direct') == 'direct'
    assert runtime.resolve_workflow_engine('auto') == 'direct'
    assert runtime.resolve_workflow_engine() == 'langgraph'


@pytest.mark.parametrize('value', ['langgrahp', '', 1, False])
def test_invalid_session_engine_is_rejected(value):
    with pytest.raises(ValueError, match='auto, direct or langgraph'):
        runtime.resolve_workflow_engine(value)


def test_runtime_exposes_selected_engine_and_accepts_session_override(monkeypatch, tmp_path):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    monkeypatch.setenv('PIPELINE_ENGINE', 'langgraph')
    with runtime.create_runtime(demo=True, data_path=tmp_path, engine='auto') as active:
        assert active.workflow_engine == 'direct'
        assert isinstance(active.query, runtime.QueryPipeline)
    assert runtime.resolve_workflow_engine() == 'langgraph'


def test_auto_fallback_builds_working_python_runtime(monkeypatch, tmp_path):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('QUERY_PROFILE', 'full')
    monkeypatch.setenv('PIPELINE_ENGINE', 'auto')
    monkeypatch.setattr(runtime, '_langgraph_available', lambda: False)
    with runtime.create_runtime(demo=True, data_path=tmp_path) as active:
        assert active.workflow_engine == 'direct'
        assert active.query.answer_question('Who manages Atlas?')['insufficient_evidence']


def test_auto_full_builds_langgraph_runtime_when_installed(monkeypatch, tmp_path):
    pytest.importorskip('langgraph.graph')
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('QUERY_PROFILE', 'full')
    monkeypatch.setenv('PIPELINE_ENGINE', 'auto')
    with runtime.create_runtime(demo=True, data_path=tmp_path) as active:
        assert active.workflow_engine == 'langgraph'
        assert hasattr(active.query, 'graph')
