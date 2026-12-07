"""Live inspector checks use scripted demo responses and isolated temporary files."""
import json
from pathlib import Path

from app.pipeline_view import flow_dot, run_with_trace
from src.runtime import create_runtime
from src.tracing import trace_run


def local_demo_environment(monkeypatch):
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')


def test_ingestion_trace_shows_real_parser_notes_staging_commit_and_index(monkeypatch, tmp_path):
    local_demo_environment(monkeypatch)
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya.', encoding='utf-8')
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        with trace_run('ingestion') as trace:
            report = runtime.ingestion.ingest_document(source)
        assert report['status'] == 'ingested'
        complete = {event['stage']: event for event in trace.events if event['status'] == 'completed'}
        assert complete['parser']['payload']['chunks'][0]['text'] == source.read_text(encoding='utf-8')
        assert complete['extraction']['payload']['content'] == source.read_text(encoding='utf-8')
        assert complete['graph']['payload']['result']['memory_id'] in runtime.graph_store.memories
        assert 'staged' in complete['graph']['payload']['persistence']
        assert complete['storage']['payload']['partial'] is False
        assert complete['indexing']['payload']['up_to_date'] is True
        with trace_run('ingestion') as duplicate:
            assert runtime.ingestion.ingest_document(source)['status'] == 'skipped_duplicate'
        assert not any(event['stage'] == 'parser' for event in duplicate.events)


def test_failed_replacement_records_rollback_and_keeps_committed_note(monkeypatch, tmp_path):
    local_demo_environment(monkeypatch)
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya.', encoding='utf-8')
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        assert runtime.ingestion.ingest_document(source)['status'] == 'ingested'
        before = runtime.graph_store.snapshot()
        source.write_text('Atlas is managed by Arun.', encoding='utf-8')
        def fail(*args, **kwargs):
            raise ValueError('controlled graph rejection')
        monkeypatch.setattr(runtime.ingestion.graph_agent, 'ingest_note', fail)
        with trace_run('ingestion') as trace:
            result = runtime.ingestion.ingest_document(source, replace=True)
        assert result['status'] == 'failed'
        assert runtime.graph_store.snapshot() == before
        storage = [event for event in trace.events if event['stage'] == 'storage']
        assert storage[-1]['status'] == 'failed'
        assert storage[-1]['payload']['staging_snapshot_restored'] is True
        assert not any(event['status'] == 'completed' for event in storage)


def test_diagram_handles_skips_errors_without_inserting_document_text():
    events = [{'stage': 'query', 'status': 'completed', 'payload': 'injected\" DOT -> command'},
              {'stage': 'retrieval', 'status': 'started'}]
    dot = flow_dot('question', events, 'failed')
    assert 'Failed' in dot and 'Not run' in dot
    assert 'injected' not in dot


def test_ingestion_diagram_does_not_hide_an_earlier_failed_chunk():
    events = [{'stage': 'extraction', 'status': 'failed', 'item': 0},
              {'stage': 'extraction', 'status': 'completed', 'item': 1}]
    assert 'Some items failed' in flow_dot('ingestion', events, 'failed')


def test_ui_runner_marks_a_returned_failed_ingestion_report_as_failed(monkeypatch):
    from contextlib import nullcontext
    class UI:
        session_state = {}
    class Placeholder:
        def empty(self):
            pass
        def container(self):
            return nullcontext()
    monkeypatch.setattr('app.pipeline_view.show_trace', lambda *args, **kwargs: None)
    report = {'status': 'failed', 'errors': ['controlled validation failure']}
    assert run_with_trace(UI, Placeholder(), 'ingestion', {}, lambda: report) is report
    assert UI.session_state['last_pipeline_trace']['status'] == 'failed'


def test_streamlit_inspector_uses_clean_app_and_background_event_queue(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from verification.ui_helpers import configure_ui, seed_demo, sign_in
    accounts = configure_ui(monkeypatch, tmp_path)
    _, ingestion = seed_demo(accounts)
    path = Path(__file__).resolve().parents[1] / 'app' / 'chatbot_app.py'
    app = AppTest.from_file(str(path), default_timeout=15).run()
    assert not app.exception
    sign_in(app)
    next(toggle for toggle in app.toggle if toggle.label == 'Dev').set_value(True).run()
    # The parser/ingestion smoke checks above run the actual upload pipeline.
    # AppTest cannot operate file_uploader, so inspect that captured run here.
    app.session_state['ingestion_trace'] = ingestion
    app.run()
    assert not app.exception and not app.json
    next(box for box in app.selectbox if box.label == 'Module').select('parser').run()
    assert not app.exception and app.json
    assert ingestion['kind'] == 'ingestion' and ingestion['status'] == 'completed'
    assert ingestion['metadata']['mode'] == 'scripted_demo'
    assert {'parser', 'extraction', 'graph', 'storage', 'indexing'} <= {
        e['stage'] for e in ingestion['events']}
    next(radio for radio in app.radio if radio.label == 'Answer using').set_value('Documents').run()
    app.chat_input[0].set_value('Who manages Atlas?').run()
    assert not app.exception
    query = app.session_state['question_trace']
    assert query['run_id'] != ingestion['run_id']
    assert query['kind'] == 'question' and query['status'] == 'completed'
    final = next(e for e in query['events'] if e['stage'] == 'answer' and e['status'] == 'completed')
    assert 'Maya' in final['payload']['output']['answer_text']
    assert final['payload']['output']['sources'][0]['doc_id'] == 'demo_atlas'
    assert 'reasoning_steps' not in json.dumps(query)
    next(box for box in app.selectbox if box.label == 'Run').select('question_trace').run()
    next(box for box in app.selectbox if box.label == 'Module').select('critic').run()
    assert not app.exception
    assert any('Critic review' in expander.label for expander in app.expander)
    assert len(app.get('download_button')) == 1
    next(toggle for toggle in app.toggle if toggle.label == 'Dev').set_value(False).run()
    assert not app.exception
    assert not any(box.label in ('Inspect', 'Module') for box in app.selectbox)
