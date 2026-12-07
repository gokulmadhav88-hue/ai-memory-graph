from threading import Event
from time import monotonic, sleep
from streamlit.testing.v1 import AppTest
from verification.ui_helpers import ROOT, configure_ui, sign_in
from app import ingestion_jobs as jobs
from src.ingestion.control import checkpoint


def test_finished_upload_refreshes_outer_controls_once(monkeypatch):
    from app.chatbot_app import _upload_progress
    import pytest
    class Rerun(Exception):
        pass
    class Page:
        session_state = {'upload_was_active': True}
        def rerun(self):
            raise Rerun()
    monkeypatch.setattr(jobs, 'busy', lambda: False)
    monkeypatch.setattr(jobs, 'snapshot', lambda *args: None)
    page = Page()
    with pytest.raises(Rerun):
        _upload_progress(page, None, None, None)
    assert page.session_state['upload_was_active'] is False
    _upload_progress(page, None, None, None)  # No rerun loop.


def test_navigation_keeps_job_alive_and_explicit_stop_rolls_back(monkeypatch, tmp_path):
    accounts = configure_ui(monkeypatch, tmp_path)
    user = accounts.bootstrap_admin()['user_id']
    workspace = accounts.ensure_default_workspace(user, backend='demo')
    from src.ingestion.graph_agent import GraphAgent
    entered, release = Event(), Event()
    original = GraphAgent._resolve
    def block(self, entity, note_id):
        value = original(self, entity, note_id)
        entered.set()
        release.wait(15)
        checkpoint()
        return value
    monkeypatch.setattr(GraphAgent, '_resolve', block)
    jobs.start(accounts, user, workspace, [('one.txt', b'Atlas is managed by Alice. This is a private project document.')], demo=True, dev=True)
    try:
        assert entered.wait(3)
        app = AppTest.from_file(str(ROOT / 'app/chatbot_app.py'), default_timeout=5).run()
        sign_in(app)
        next(r for r in app.radio if r.label == 'Answer using').set_value('Documents').run()
        next(r for r in app.radio if r.label == 'Answer using').set_value('Chat').run()
        app.toggle[0].set_value(True).run()
        next(s for s in app.selectbox if s.label == 'Inspect').select('Stored graph').run()
        assert not app.exception
        assert jobs.snapshot(accounts, user, workspace)['status'] == 'running'
        next(b for b in app.button if b.label == 'Stop processing').click().run()
        assert jobs.snapshot(accounts, user, workspace)['status'] == 'stopping'
    finally:
        release.set()
    deadline = monotonic() + 3
    while jobs.busy() and monotonic() < deadline:
        sleep(.01)
    assert jobs.snapshot(accounts, user, workspace)['status'] == 'stopped'
    app.run()
    assert not app.exception
    assert accounts.usage(user, workspace['workspace_id'])['documents'] == 0
