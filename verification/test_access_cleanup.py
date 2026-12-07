"""Signing out clears private data even when an external client is broken."""
from types import SimpleNamespace

import pytest

from app.access import enforce_access, sign_out


class Rerun(BaseException):
    pass


class Stop(BaseException):
    pass


class Identity(dict):
    is_logged_in = True


class UI:
    def __init__(self, *, oidc=False, logout_error=False):
        self.session_state = {}
        self.user = Identity(email='member@example.com', email_verified=True) if oidc else SimpleNamespace(is_logged_in=False)
        self.logout_error = logout_error
        self.calls = []
        self.errors = []
        self.sidebar = SimpleNamespace(caption=lambda value: self.calls.append(('caption', value)))

    def rerun(self):
        self.calls.append(('rerun',))
        raise Rerun()

    def stop(self):
        raise Stop()

    def logout(self):
        assert not self.session_state, 'Private state must be cleared before provider logout'
        self.calls.append(('logout',))
        if self.logout_error:
            raise RuntimeError('provider-secret-that-must-not-be-displayed')

    def error(self, text):
        self.errors.append(text)


@pytest.mark.parametrize('oidc', [False, True])
def test_all_private_state_is_cleared_even_when_client_close_fails(oidc):
    ui = UI(oidc=oidc)
    closed = []
    def fail_close():
        closed.append('runtime')
        raise OSError('private transport details')
    ui.session_state.update(identity={'user_id': 'private'}, messages=[{'content': 'private'}],
        last_pipeline_trace={'parser': 'private document'}, benchmark_status_path='private',
        runtime=SimpleNamespace(close=fail_close), chat_client=SimpleNamespace(close=lambda: closed.append('chat')))
    with pytest.raises(Rerun):
        sign_out(ui)
    assert closed == ['runtime', 'chat'] and ui.session_state == {}
    assert (('logout',) in ui.calls) is oidc
    assert ui.calls[-1] == ('rerun',)


def test_failed_oidc_logout_does_not_restore_local_identity_or_expose_provider_error():
    ui = UI(oidc=True, logout_error=True)
    ui.session_state['identity'] = {'user_id': 'private'}
    with pytest.raises(Stop):
        sign_out(ui)
    assert not ui.session_state and ui.errors
    assert 'provider-secret' not in ' '.join(ui.errors)
    assert ('rerun',) not in ui.calls


def test_authorized_oidc_gate_leaves_one_signout_control_to_the_application():
    ui = UI(oidc=True)
    settings = SimpleNamespace(auth_required=True, allowed_emails=('member@example.com',))
    # UI has no sidebar.button: a second auth-layer button would reproduce the
    # application's duplicate Sign out control instead of using its handler.
    enforce_access(ui, settings)
    assert ui.calls == [('caption', 'Signed in as member@example.com')]
