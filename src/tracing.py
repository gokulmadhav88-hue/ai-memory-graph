"""Opt-in, bounded snapshots of application stage outputs for the live inspector.

This is observation only: it makes no model calls and does not change pipeline
decisions. A trace captures the current run's document/evidence content, so the UI
must enable it explicitly and use appropriate demonstration documents.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields, is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
import json
import math
import re
from threading import RLock
from time import perf_counter
from uuid import uuid4


_CURRENT_TRACE = ContextVar('memory_graph_current_trace', default=None)
_SECRET_NAMES = ('apikey', 'password', 'passwd', 'secret', 'authorization',
                 'credentials', 'accesstoken', 'refreshtoken', 'privatekey',
                 'systemprompt', 'chainofthought', 'reasoningcontent')
_HIDDEN_FIELDS = {'thinking', 'configuration', 'environment', 'env'}


def _snapshot(value, reasons, depth=0):
    """Copy only JSON data, with deterministic limits and sensitive-field filtering."""
    if depth > 8:
        reasons.add('maximum nesting depth')
        return '[trace truncated: nesting depth]'
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, Enum):
        return _snapshot(value.value, reasons, depth + 1)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, str):
        # Do not expose recognizable transport credentials if an error contains one.
        value = re.sub(r'(?i)bearer\s+[^\s,;]+', 'Bearer [redacted]', value)
        value = re.sub(r'\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}', '[redacted API key]', value)
        if len(value) > 4000:
            reasons.add('text over 4000 characters')
            return value[:4000] + '\n[trace truncated: remaining text omitted]'
        return value
    if is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, dict):
        result = {}
        for i, (key, item) in enumerate(value.items()):
            if i >= 50:
                reasons.add('mapping over 50 fields')
                result['_trace_omitted_fields'] = len(value) - 50
                break
            name = str(key) if isinstance(key, (str, int, float, bool)) else '[non-text key]'
            normalized = re.sub(r'[^a-z0-9]', '', name.lower())
            if normalized in _HIDDEN_FIELDS or any(word in normalized for word in _SECRET_NAMES):
                result[name] = '[redacted]'
            else:
                result[name] = _snapshot(item, reasons, depth + 1)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        if isinstance(value, (set, frozenset)) and all(isinstance(x, (str, int, float)) for x in value):
            value = sorted(value, key=str)
        result = []
        for i, item in enumerate(value):
            if i >= 50:
                reasons.add('sequence over 50 items')
                result.append({'_trace_omitted_items': len(value) - 50})
                break
            result.append(_snapshot(item, reasons, depth + 1))
        return result
    # Avoid repr()/str() of unknown provider/client objects, which may contain keys.
    return '[not captured: ' + type(value).__name__ + ']'


class TraceRecorder:
    """Thread-safe event snapshots, capped at 120 events and about 300 KiB."""
    def __init__(self, kind, *, on_event=None, metadata=None, max_events=120,
                 max_bytes=300 * 1024):
        self.run_id = uuid4().hex
        self.kind = str(kind)[:80]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.finished_at = None
        self.status = 'running'
        self._elapsed_final = None
        self._started = perf_counter()
        self._events = []
        self._lock = RLock()
        self._bytes = 0
        self.max_events = max(1, min(int(max_events), 120))
        self.max_bytes = max(1024, min(int(max_bytes), 300 * 1024))
        self.dropped_events = 0
        self.observer_errors = 0
        self.on_event = on_event
        reasons = set()
        self.metadata = _snapshot(metadata or {}, reasons)
        metadata_json = json.dumps(self.metadata, ensure_ascii=False)
        if len(metadata_json.encode('utf-8')) > 4096:
            self.metadata = {'_trace_truncated': True, 'preview': metadata_json[:2000]}

    @property
    def events(self):
        with self._lock:
            return deepcopy(self._events)

    def record(self, stage, status, payload=None, *, attempt=None, item=None):
        reasons = set()
        event = {'sequence': 0, 'stage': str(stage)[:80], 'status': str(status)[:30],
                 'elapsed_seconds': round(perf_counter() - self._started, 6),
                 'payload': _snapshot(payload, reasons)}
        if attempt is not None:
            event['attempt'] = _snapshot(attempt, reasons)
        if item is not None:
            event['item'] = _snapshot(item, reasons)
        if reasons:
            event['truncated'] = True
            event['truncation_reasons'] = sorted(reasons)
        payload_json = json.dumps(event['payload'], ensure_ascii=False)
        if len(payload_json.encode('utf-8')) > 14000:
            # Preserve a useful bounded preview; never silently present it as full data.
            event['payload'] = {'_trace_truncated': True, 'preview_json': payload_json[:3000]}
            event['truncated'] = True
            event.setdefault('truncation_reasons', []).append('event payload over 14000 bytes')
        with self._lock:
            event['sequence'] = len(self._events) + 1
            size = len(json.dumps(event, ensure_ascii=False).encode('utf-8'))
            if len(self._events) >= self.max_events or self._bytes + size > self.max_bytes:
                self.dropped_events += 1
                return False
            self._events.append(event)
            self._bytes += size
        if callable(self.on_event):
            try:
                self.on_event(deepcopy(event))
            except Exception:
                # A failed inspector must not interrupt ingestion or alter an answer.
                with self._lock:
                    self.observer_errors += 1
        return True

    def finish(self, status='completed'):
        with self._lock:
            self.status = status
            self.finished_at = datetime.now(timezone.utc).isoformat()
            self._elapsed_final = round(perf_counter() - self._started, 6)

    def export(self):
        with self._lock:
            return {'run_id': self.run_id, 'kind': self.kind, 'status': self.status,
                    'elapsed_seconds': (self._elapsed_final if self._elapsed_final is not None
                                        else round(perf_counter() - self._started, 6)),
                    'started_at': self.started_at, 'finished_at': self.finished_at,
                    'metadata': deepcopy(self.metadata), 'events': deepcopy(self._events),
                    'dropped_events': self.dropped_events,
                    'observer_errors': self.observer_errors,
                    'truncated': bool(self.dropped_events or any(e.get('truncated') for e in self._events)),
                    'limits': {'max_events': self.max_events, 'max_payload_bytes_before_preview': 14000,
                               'max_total_event_bytes': self.max_bytes},
                    'scope': 'Application stage outputs; no model hidden thinking or environment configuration.'}


@contextmanager
def trace_run(kind, *, on_event=None, metadata=None):
    recorder = TraceRecorder(kind, on_event=on_event, metadata=metadata)
    token = _CURRENT_TRACE.set(recorder)
    try:
        yield recorder
    except BaseException:
        recorder.finish('failed')
        raise
    else:
        recorder.finish()
    finally:
        _CURRENT_TRACE.reset(token)


def emit(stage, status, payload=None, *, attempt=None, item=None):
    """Observe an actual stage result only when the current request opted in."""
    recorder = _CURRENT_TRACE.get()
    if recorder is None:
        return False
    try:
        if callable(payload):
            payload = payload()
        return recorder.record(stage, status, payload, attempt=attempt, item=item)
    except Exception:
        # Serialization/inspection errors are observational too.
        with recorder._lock:
            recorder.observer_errors += 1
        return False


def is_tracing():
    """Avoid constructing optional large stage payloads for ordinary requests."""
    return _CURRENT_TRACE.get() is not None
