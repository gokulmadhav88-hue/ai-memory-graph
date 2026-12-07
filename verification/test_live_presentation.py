import json
from pathlib import Path

from app.presentation import save_answer, answer_html


def test_saved_real_answer_is_persistent_and_html_escapes_document_text(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'qwen2.5:3b')
    response = {'answer_text': 'Maya [F1]', 'sources': [{'doc_id': 'atlas'}],
                'evidence': [{'subject': 'Atlas', 'relation': 'managed_by', 'object': 'Maya'}],
                'timings_seconds': {'total': 3.2}, 'insufficient_evidence': False}
    record = save_answer(tmp_path, '<script>Question</script>', response, {'events': []})
    assert json.loads((tmp_path / 'latest-answer.json').read_text()) == record
    html = (tmp_path / 'latest-answer.html').read_text()
    assert '<script>' not in html and '&lt;script&gt;' in html
    assert 'qwen2.5:3b' in html and 'managed_by' in html
    assert 'not a 199-question benchmark result' in html


def test_actual_cloud_page_has_simple_instructions_graph_and_live_question(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from verification.ui_helpers import configure_ui, seed_demo, sign_in
    accounts = configure_ui(monkeypatch, tmp_path)
    runtime, _ = seed_demo(accounts)
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / 'app/chatbot_app.py'), default_timeout=20).run()
    sign_in(app)
    assert not app.exception
    assert any(b.label == 'Read files' for b in app.button)
    assert not any(box.label in ('Inspect', 'Module') for box in app.selectbox)
    assert any(button.label == 'Benchmark comparison' for button in app.button)
    assert any('MB uploaded' in caption.value for caption in app.caption)
    next(radio for radio in app.radio if radio.label == 'Answer using').set_value('Documents').run()
    app.chat_input[0].set_value('Who manages Atlas?').run()
    assert not app.exception
    assert 'Maya' in app.session_state['messages'][-1]['content']
    assert not any(button.label.startswith('Download this answer') for button in app.get('download_button'))
    identity = app.session_state['identity']
    workspace_id = app.session_state['loaded_workspace']
    assert accounts.load_messages(identity['user_id'], workspace_id)[-1]['response']['sources']
    next(toggle for toggle in app.toggle if toggle.label == 'Dev').set_value(True).run()
    next(box for box in app.selectbox if box.label == 'Inspect').select('Stored graph').run()
    assert not app.exception
    assert any('2 nodes' in caption.value and '1 relationships' in caption.value for caption in app.caption)
    assert any(button.label == 'Download displayed graph' for button in app.get('download_button'))
    next(box for box in app.checkbox if box.label == 'Include database bookkeeping nodes').check().run()
    assert not app.exception
    assert any('separate from extracted entities' in caption.value for caption in app.caption)
    assert len(runtime.graph_store.nodes) == 2 and len(runtime.graph_store.edges) == 1


def test_failed_attempt_keeps_previous_supported_demonstration(tmp_path):
    good = {'answer_text': 'Maya [E1]', 'sources': [{'doc_id': 'atlas'}], 'evidence': [],
            'timings_seconds': {'total': 1}, 'insufficient_evidence': False}
    save_answer(tmp_path, 'Who manages Atlas?', good)
    before = (tmp_path / 'latest-answer.json').read_bytes()
    save_answer(tmp_path, 'Try again', dict(good, processing_error=True, sources=[], insufficient_evidence=True))
    assert (tmp_path / 'latest-answer.json').read_bytes() == before
    assert (tmp_path / 'latest-attempt.json').exists()
