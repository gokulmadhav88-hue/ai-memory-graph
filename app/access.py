"""Team access uses trusted OIDC claims and an explicit allowlist."""
import logging

def password_login(st, accounts):
    accounts.bootstrap_admin()
    if 'identity' not in st.session_state:
        st.title('AI Memory Graph')
        st.caption('Sign in to return to your chats and documents.')
        with st.form('sign-in'):
            username = st.text_input('Username', max_chars=128)
            password = st.text_input('Password', type='password', max_chars=1024)
            submitted = st.form_submit_button('Sign in', type='primary')
        if submitted:
            identity = accounts.authenticate(username, password)
            if identity:
                st.session_state['identity'] = identity
                st.rerun()
            st.error('Incorrect username or password.')
        st.stop()
    return st.session_state['identity']


def _clear_session(st):
    """A broken connection must not keep an identity or document trace alive."""
    for name in ('runtime', 'chat_client'):
        resource = st.session_state.get(name)
        if resource is not None:
            try:
                resource.close()
            except Exception as exc:
                logging.getLogger(__name__).warning('Sign-out cleanup failed (%s)', type(exc).__name__)
    for key in list(st.session_state):
        del st.session_state[key]


def sign_out(st):
    oidc_logged_in = bool(getattr(getattr(st, 'user', None), 'is_logged_in', False))
    _clear_session(st)
    if oidc_logged_in:
        try:
            st.logout()
        except Exception as exc:
            logging.getLogger(__name__).warning('Team sign-out failed (%s)', type(exc).__name__)
            st.error('Your local session was cleared, but team sign-out could not finish. Retry team sign-out.')
            st.stop()
            return
    st.rerun()

def authorized_identity(claims, allowed_emails):
    email = claims.get('email')
    return (isinstance(email, str) and email.casefold().strip() in allowed_emails
            and claims.get('email_verified') is True)


def enforce_access(st, settings):
    if not settings.auth_required:
        return
    # An unconfigured provider or a test session may have no identity fields.
    if not getattr(st.user, 'is_logged_in', False):
        st.info('Sign in to access your team workspace.')
        if st.button('Sign in'):
            try:
                st.login()
            except Exception:
                st.error('Team sign-in is not configured. The administrator must configure OIDC secrets.')
        st.stop()
    if not authorized_identity(dict(st.user), settings.allowed_emails):
        st.error('This account is not permitted to access the team workspace.')
        if st.button('Sign out', key='oidc-denied-signout'):
            sign_out(st)
        st.stop()
    st.sidebar.caption(f"Signed in as {st.user['email']}")
    # The chat/benchmark page owns the single Sign out button. Its shared handler
    # clears password-session data and the optional OIDC session together.
