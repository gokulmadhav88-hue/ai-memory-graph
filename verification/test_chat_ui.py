"""Login, saved chats, and a clean general-chat surface without graph services."""
import json

from streamlit.testing.v1 import AppTest

from verification.ui_helpers import ROOT, configure_ui, sign_in


class ChatModel:
    def __init__(self):
        self.closed = False

    def complete(self, prompt, **kwargs):
        assert json.loads(prompt)['question'] == 'Hi there'
        return 'Hello from the connected chat model.'

    def close(self):
        self.closed = True


def test_login_free_chat_and_restore_after_logout_without_graph_services(monkeypatch, tmp_path):
    accounts = configure_ui(monkeypatch, tmp_path, backend='cloud')
    calls = []
    def fail_runtime(**kwargs):
        calls.append(kwargs)
        raise AssertionError('General chat must work with graph services disconnected')
    model = ChatModel()
    monkeypatch.setattr('src.runtime.create_runtime', fail_runtime)
    monkeypatch.setattr('src.llm_client.for_agent', lambda agent: model)
    app = AppTest.from_file(str(ROOT / 'app/chatbot_app.py'), default_timeout=20).run()
    assert not app.exception and len(app.text_input) == 2 and not app.chat_input
    sign_in(app, password='incorrect')
    assert app.error and not app.chat_input
    sign_in(app)
    assert app.session_state['identity']['username'] == 'admin'
    assert app.chat_input and not calls
    assert not app.toggle[0].value
    assert not any(box.label in ('Module', 'Inspect') for box in app.selectbox)
    assert not any(expander.label == 'Response diagnostics' for expander in app.expander)
    app.chat_input[0].set_value('Hi there').run()
    assert not app.exception and not calls
    assert app.session_state['messages'][-1]['content'] == 'Hello from the connected chat model.'
    identity = app.session_state['identity']
    workspace_id = app.session_state['loaded_workspace']
    assert len(accounts.load_messages(identity['user_id'], workspace_id)) == 2
    next(button for button in app.button if button.label == 'Sign out').click().run()
    assert not app.exception and not app.chat_input and model.closed
    sign_in(app)
    assert app.session_state['loaded_workspace'] == workspace_id
    assert app.session_state['messages'][-1]['content'] == 'Hello from the connected chat model.'
    assert not calls
    assert not any(expander.label == 'Response diagnostics' for expander in app.expander)


def test_new_chat_has_its_own_restorable_conversation(monkeypatch, tmp_path):
    accounts = configure_ui(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / 'app/chatbot_app.py'), default_timeout=20).run()
    sign_in(app)
    first = app.session_state['loaded_workspace']
    app.chat_input[0].set_value('First conversation').run()
    assert not app.exception and len(app.session_state['messages']) == 2
    next(button for button in app.button if button.label == 'New chat').click().run()
    second = app.session_state['loaded_workspace']
    assert second != first and app.session_state['messages'] == []
    picker = next(box for box in app.selectbox if box.label == 'Saved chats')
    picker.select(first).run()
    assert not app.exception and app.session_state['messages'][0]['content'] == 'First conversation'
    identity = app.session_state['identity']
    assert len(accounts.list_workspaces(identity['user_id'], backend='demo')) == 2
