"""Isolated account/workspace setup shared by the application smoke checks."""
from pathlib import Path

from src.accounts import AccountStore
from src.runtime import create_runtime
from src.tracing import trace_run


ROOT = Path(__file__).resolve().parents[1]


def configure_ui(monkeypatch, tmp_path, *, backend='demo'):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('APP_ACCOUNT_DB', str(tmp_path / 'accounts.sqlite3'))
    monkeypatch.setenv('APP_DEFAULT_WORKSPACE', backend)
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    monkeypatch.setenv('QUERY_PROFILE', 'full')
    monkeypatch.setenv('QUERY_TIMEOUT_SECONDS', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    return AccountStore()


def sign_in(app, *, username='admin', password='admin'):
    next(field for field in app.text_input if field.label == 'Username').set_value(username)
    next(field for field in app.text_input if field.label == 'Password').set_value(password)
    next(button for button in app.button if button.label == 'Sign in').click().run()
    assert not app.exception
    return app


def seed_demo(accounts):
    identity = accounts.bootstrap_admin()
    workspace = accounts.ensure_default_workspace(identity['user_id'], backend='demo')
    runtime = create_runtime(demo=True, account_store=accounts, user_id=identity['user_id'],
                             workspace_id=workspace['workspace_id'])
    source = ROOT / 'data/raw_documents/demo_atlas.txt'
    with trace_run('ingestion', metadata={'mode': 'scripted_demo', 'filename': source.name}) as trace:
        report = runtime.ingestion.ingest_document(source)
    assert report['status'] == 'ingested'
    accounts.record_document(identity['user_id'], workspace['workspace_id'], report['doc_id'],
                             source.name, source.stat().st_size, metadata=report)
    return runtime, trace.export()
