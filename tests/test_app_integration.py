"""Exercise the actual Streamlit app and its connected demo pipeline."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from verification.ui_helpers import configure_ui, seed_demo, sign_in


APP = Path(__file__).resolve().parents[1] / 'app' / 'chatbot_app.py'


def test_app_sample_and_cited_chat(tmp_path, monkeypatch):
    accounts = configure_ui(monkeypatch, tmp_path)
    seed_demo(accounts)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    sign_in(app)
    next(radio for radio in app.radio if radio.label == 'Answer using').set_value('Documents').run()
    assert not app.exception
    app.chat_input[0].set_value('Who manages Atlas?').run()
    assert not app.exception and 'Maya' in app.session_state['messages'][-1]['content']
    assert app.session_state['messages'][-1]['response']['sources']


def test_app_production_chat_needs_login_but_no_document_connection(tmp_path, monkeypatch):
    configure_ui(monkeypatch, tmp_path, backend='cloud')
    def no_document_runtime(**kwargs):
        raise AssertionError('Opening general chat must not connect graph or vector services')
    monkeypatch.setattr('src.runtime.create_runtime', no_document_runtime)
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception and not app.chat_input
    sign_in(app)
    assert app.chat_input and not app.exception
    assert not app.toggle[0].value
    assert not any(box.label in ('Module', 'Inspect') for box in app.selectbox)
