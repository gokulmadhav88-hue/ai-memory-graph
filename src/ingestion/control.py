"""Cooperative ingestion cancellation; cancellation never becomes partial success."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

_CONTROL = ContextVar('ingestion_control', default=None)


class IngestionStopped(BaseException):
    """Bypass ordinary per-chunk repair handlers; transaction handlers restore state."""


@contextmanager
def ingestion_control(event, seconds=1800):
    token = _CONTROL.set({'event': event, 'deadline': monotonic() + seconds, 'committing': False})
    try:
        yield
    finally:
        _CONTROL.reset(token)


def checkpoint():
    control = _CONTROL.get()
    if control and not control['committing'] and (control['event'].is_set() or monotonic() >= control['deadline']):
        raise IngestionStopped('Processing stopped or its time limit was reached')


def commit_barrier():
    checkpoint()
    control = _CONTROL.get()
    if control:
        control['committing'] = True


def remaining_timeout(configured):
    checkpoint()
    control = _CONTROL.get()
    if control and not control['committing']:
        return min(configured, max(.01, control['deadline'] - monotonic()))
    return configured


