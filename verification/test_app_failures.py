"""Operational failures have safe UI outcomes without hiding programming errors."""
from contextlib import nullcontext
import sqlite3
from types import SimpleNamespace

import pytest

from app.chatbot_app import _account_call, _retry_indexing, _show_configuration_issue
from src.accounts import WorkspaceAccessError
from src.llm_client import LLMError
from src.settings import ConfigurationError
from src.stores.errors import StoreError


class Stop(BaseException):
    pass


class UI:
    def __init__(self):
        self.session_state = {}
        self.errors, self.infos, self.successes, self.details = [], [], [], []

    def error(self, message):
        self.errors.append(message)

    def info(self, message):
        self.infos.append(message)

    def success(self, message):
        self.successes.append(message)

    def text(self, message):
        self.details.append(message)

    def expander(self, *args, **kwargs):
        return nullcontext()

    def stop(self):
        raise Stop()


@pytest.mark.parametrize('failure', [sqlite3.OperationalError('private/path/database is locked'),
                                    OSError('private disk mount unavailable')])
def test_account_storage_failure_clears_private_state_and_stops_the_page(failure):
    ui = UI()
    closed = []
    ui.session_state.update(identity={'user_id': 'private'}, messages=['private conversation'],
        last_pipeline_trace={'output': 'private passage'},
        runtime=SimpleNamespace(close=lambda: closed.append(True)))
    def unavailable():
        raise failure
    with pytest.raises(Stop):
        _account_call(ui, unavailable)
    assert not ui.session_state and closed == [True]
    assert len(ui.errors) == 1 and 'storage' in ui.errors[0]
    assert 'private' not in ui.errors[0] and 'locked' not in ui.errors[0]


def test_stale_workspace_access_remains_a_recoverable_access_error():
    ui = UI()
    ui.session_state['identity'] = {'user_id': 'current'}
    with pytest.raises(WorkspaceAccessError):
        _account_call(ui, lambda: (_ for _ in ()).throw(WorkspaceAccessError('namespace rotated')))
    assert ui.session_state['identity'] and not ui.errors


def test_account_boundary_does_not_hide_a_programming_error():
    ui = UI()
    with pytest.raises(KeyError):
        _account_call(ui, lambda: {}['missing'])
    assert not ui.errors


@pytest.mark.parametrize('failure', [StoreError('private graph driver error'),
    LLMError('private model transport error'), ConfigurationError('private setup detail'),
    OSError('private disk permission error')])
def test_indexing_retry_handles_unavailable_services_without_a_page_exception(monkeypatch, failure):
    ui = UI()
    def unavailable(*args, **kwargs):
        raise failure
    monkeypatch.setattr('app.chatbot_app._runtime', unavailable)
    assert _retry_indexing(ui, object(), 'owner', {'workspace_id': 'workspace'}, False) is False
    assert ui.errors and not ui.successes
    assert 'private' not in ui.errors[0]


def test_failed_indexing_can_be_retried_and_reports_success_only_after_completion(monkeypatch):
    ui = UI()
    results = [[{'error': 'private provider data'}], []]
    runtime = SimpleNamespace(ingestion=SimpleNamespace(graph_agent=SimpleNamespace(
        flush_vector_outbox=lambda: results.pop(0))))
    monkeypatch.setattr('app.chatbot_app._runtime', lambda *args: runtime)
    assert not _retry_indexing(ui, object(), 'owner', {}, False)
    assert ui.errors and not ui.successes and 'private' not in ui.errors[0]
    assert _retry_indexing(ui, object(), 'owner', {}, False)
    assert ui.successes == ['Index updated.']


def test_indexing_boundary_does_not_hide_a_programming_error(monkeypatch):
    ui = UI()
    def broken(*args, **kwargs):
        raise TypeError('incorrect internal call')
    monkeypatch.setattr('app.chatbot_app._runtime', broken)
    with pytest.raises(TypeError):
        _retry_indexing(ui, object(), 'owner', {}, False)
    assert not ui.errors


@pytest.mark.parametrize('dev', [False, True])
def test_configuration_keys_are_shown_only_in_dev(dev):
    ui = UI()
    _show_configuration_issue(ui, ConfigurationError('Set ALLOW_WEB_SEARCH and TAVILY_API_KEY'), dev=dev)
    assert ui.infos and all('TAVILY_API_KEY' not in message for message in ui.infos)
    assert bool(ui.details) is dev
