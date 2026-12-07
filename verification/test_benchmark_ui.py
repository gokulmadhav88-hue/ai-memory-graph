from pathlib import Path
import io
import json
import time
import zipfile

import pytest

from app import benchmark_jobs as jobs
from eval.locomo_benchmark import sha


def bundle_fixture(tmp_path):
    folder = tmp_path / 'bundle'
    (folder / 'documents').mkdir(parents=True)
    doc = folder / 'documents' / 'atlas.txt'
    doc.write_text('Atlas is managed by Maya. Atlas is a document search project. '
                   'The team combines document parsing, structured extraction and graph storage. '
                   'Maya coordinates integration work and source verification.', encoding='utf-8')
    cases = [{'case_id': str(i), 'sample_id': 0, 'category': 4, 'question': 'Who manages Atlas?',
              'reference': 2005 if i == 2 else 'Maya', 'baseline_metrics': {'f1': 1, 'exact_match': 1},
              'split': 'pilot' if i < 2 else 'heldout'} for i in range(3)]
    (folder / 'cases.jsonl').write_text('\n'.join(json.dumps(c) for c in cases))
    manifest = {'questions': 3, 'sample_ids': [0], 'cases_sha256': sha(folder / 'cases.jsonl'),
                'document_sha256': {'atlas.txt': sha(doc)}}
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    return folder


def archive(folder):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as zipped:
        for path in folder.rglob('*'):
            if path.is_file():
                zipped.write(path, 'benchmark/' + path.relative_to(folder).as_posix())
    return out.getvalue()


def test_bundle_upload_validates_hashes_and_rejects_traversal(tmp_path):
    source = bundle_fixture(tmp_path)
    blob = archive(source)
    installed = jobs.install_bundle(blob, tmp_path / 'installed')
    assert len(jobs.read_bundle(installed)[1]) == 3
    assert jobs.install_bundle(blob, tmp_path / 'installed') == installed
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as zipped:
        zipped.writestr('benchmark/../../escape.txt', 'bad')
    with pytest.raises(ValueError, match='Unsafe'):
        jobs.install_bundle(out.getvalue(), tmp_path / 'installed')
    (source / 'documents/atlas.txt').write_text('changed')
    with pytest.raises(ValueError, match='manifest'):
        jobs.read_bundle(source)


def test_offline_batch_is_fast_resumable_and_never_constructs_real_models(monkeypatch, tmp_path):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'langgraph')
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    source = bundle_fixture(tmp_path)
    original = jobs.create_runtime
    def demo_only(**kwargs):
        assert kwargs['demo'] is True
        return original(**kwargs)
    monkeypatch.setattr(jobs, 'create_runtime', demo_only)
    status = jobs.start_job(tmp_path, source, True, 'all', False, 'test')
    thread = next(item['thread'] for key, item in jobs._JOBS.items() if key == status.parent.name)
    thread.join(timeout=20)
    assert not thread.is_alive()
    result = jobs.read_status(status)
    assert result['state'] == 'completed' and result['demo'] and result['questions_done'] == 3
    checkpoint = status.parent / 'results.json'
    before = checkpoint.read_text()
    jobs.start_job(tmp_path, source, True, 'all', False, 'test')
    jobs._JOBS[status.parent.name]['thread'].join(timeout=20)
    assert checkpoint.read_text() == before
    records = json.loads(before)['results']
    assert all('Maya' in r['prediction'] for r in records)


def test_benchmark_page_starts_fresh_run_and_exports_results(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import src.runtime
    from app.benchmark_view import show_benchmark
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    original = src.runtime.create_runtime
    # Server-stored bundle: the user only chooses the run, with no upload/setup.
    source = bundle_fixture(tmp_path)
    jobs.install_bundle(archive(source), tmp_path / 'data/benchmark_bundles')
    def page():
        import streamlit as st
        from pathlib import Path
        from app.benchmark_view import show_benchmark
        show_benchmark(st, Path(st.session_state['test_root']))
    standalone = AppTest.from_function(page, default_timeout=15)
    standalone.session_state['test_root'] = str(tmp_path)
    standalone.run()
    assert not standalone.exception
    assert any(b.label == 'Run same 3 questions' for b in standalone.button)
    assert len(standalone.radio) == 1 and not standalone.text_input and not standalone.checkbox
    assert not standalone.selectbox
    calls = []
    def cloud_stub(**kwargs):
        calls.append(kwargs)
        assert kwargs['demo'] is False
        return original(demo=True, data_path=tmp_path / 'ui-test-state')
    monkeypatch.setattr(jobs, 'create_runtime', cloud_stub)
    monkeypatch.setattr(jobs, 'installed_model_digests', lambda clients: {'test': 'stub'})
    next(b for b in standalone.button if b.label == 'Run same 3 questions').click().run()
    assert not standalone.exception
    path = Path(standalone.session_state['benchmark_status_path'])
    jobs._JOBS[path.parent.name]['thread'].join(timeout=20)
    standalone.run()
    assert not standalone.exception
    assert jobs.read_status(path)['state'] == 'completed'
    assert calls
    assert any(b.label == 'Download results report' for b in standalone.get('download_button'))
    assert (path.parent / 'report.html').exists()
    next(b for b in standalone.button if b.label == 'Run same 3 questions').click().run()
    second = Path(standalone.session_state['benchmark_status_path'])
    jobs._JOBS[second.parent.name]['thread'].join(timeout=20)
    assert second != path and jobs.read_status(second)['state'] == 'completed'


def test_chat_opens_owner_scoped_benchmark_and_returns_to_saved_chat(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from verification.ui_helpers import ROOT, configure_ui, sign_in
    configure_ui(monkeypatch, tmp_path)
    calls = []
    def benchmark(st, root, *, owner_id=None):
        calls.append(owner_id)
        st.header('Benchmark comparison')
    monkeypatch.setattr('app.benchmark_view.show_benchmark', benchmark)
    app = AppTest.from_file(str(ROOT / 'app/chatbot_app.py'), default_timeout=15).run()
    sign_in(app)
    workspace = app.session_state['loaded_workspace']
    identity = app.session_state['identity']
    next(b for b in app.button if b.label == 'Benchmark comparison').click().run()
    assert not app.exception and not app.chat_input
    assert calls == [identity['user_id']]
    next(b for b in app.button if b.label == 'Back to chat').click().run()
    assert not app.exception and app.chat_input
    assert app.session_state['loaded_workspace'] == workspace


def test_pause_preserves_job_and_resume_completes(monkeypatch, tmp_path):
    from threading import Event
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    source = bundle_fixture(tmp_path)
    entered, release = Event(), Event()
    original = jobs.create_runtime
    def blocked(**kwargs):
        entered.set()
        release.wait(timeout=5)
        return original(**kwargs)
    monkeypatch.setattr(jobs, 'create_runtime', blocked)
    path = jobs.start_job(tmp_path, source, True, 'all', False, 'pause-test')
    assert entered.wait(timeout=5)
    jobs.pause_job(path.parent.name)
    release.set()
    jobs._JOBS[path.parent.name]['thread'].join(timeout=20)
    assert jobs.read_status(path)['state'] == 'paused'
    jobs.start_job(tmp_path, source, True, 'all', False, 'pause-test')
    jobs._JOBS[path.parent.name]['thread'].join(timeout=20)
    assert jobs.read_status(path)['state'] == 'completed'
