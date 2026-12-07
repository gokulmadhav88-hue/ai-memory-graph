"""Opt-in query budgets for small CPU hosts; full behaviour remains the default."""
import os
from contextvars import ContextVar
from functools import wraps
from threading import RLock
from time import monotonic

_REQUEST = ContextVar('query_request_budget', default=None)


def query_scope(fn):
    """Request-scoped usage survives LangGraph worker-thread context propagation."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        # A general chat may delegate to the cited query pipeline. Nested stages
        # share the original deadline and counters rather than renewing a budget.
        if _REQUEST.get() is not None:
            return fn(*args, **kwargs)
        seconds = float(os.getenv('QUERY_TIMEOUT_SECONDS', '0'))
        if seconds != seconds or seconds < 0 or seconds > 1800:
            raise ValueError('QUERY_TIMEOUT_SECONDS must be 0..1800; 0 disables the limit')
        scope = {'deadline': monotonic() + seconds if seconds else None,
                 'usage': {}, 'lock': RLock()}
        token = _REQUEST.set(scope)
        try:
            return fn(*args, **kwargs)
        finally:
            _REQUEST.reset(token)
    return wrapped


def model_timeout(configured):
    from src.ingestion.control import remaining_timeout
    configured = remaining_timeout(configured)
    scope = _REQUEST.get()
    if scope is None or scope['deadline'] is None:
        return configured
    remaining = scope['deadline'] - monotonic()
    if remaining <= 0:
        raise TimeoutError('Question model-processing budget exhausted')
    return min(configured, remaining)


def budget_exhausted():
    scope = _REQUEST.get()
    return bool(scope and scope['deadline'] is not None and monotonic() >= scope['deadline'])


def record_usage(client, delta):
    scope = _REQUEST.get()
    if scope is not None:
        with scope['lock']:
            counts = scope['usage'].setdefault(id(client), {})
            for key, value in delta.items():
                counts[key] = counts.get(key, 0) + value


def request_usage(client):
    scope = _REQUEST.get()
    if scope is None:
        return None
    with scope['lock']:
        return dict(scope['usage'].get(id(client), {}))


def cpu_query_mode():
    profile = os.environ.get('QUERY_PROFILE', 'full').strip().lower()
    if profile not in {'full', 'cpu'}:
        raise ValueError('QUERY_PROFILE must be full or cpu')
    return profile == 'cpu'


def query_budget(full, cpu):
    return cpu if cpu_query_mode() else full
