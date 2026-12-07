"""Process-owned upload jobs. Workers own resources and never call Streamlit."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock, Thread
from time import monotonic
import logging

from src.accounts import AccountStore, WorkspaceAccessError
from src.ingestion.control import ingestion_control, checkpoint, IngestionStopped
from src.runtime import create_runtime
from src.tracing import trace_run

_LOCK = RLock()
_JOBS = {}
_ACTIVE = {'running', 'stopping'}


def _key(accounts, owner, workspace):
    row = accounts.get_workspace(owner, workspace['workspace_id'])
    if row['storage_namespace'] != workspace['storage_namespace'] or row['status'] != 'active':
        raise WorkspaceAccessError('Memory changed. Refresh before processing.')
    return str(accounts.path.resolve()), owner, row['storage_namespace']


def busy():
    with _LOCK:
        return any(j['status'] in _ACTIVE for j in _JOBS.values())


def snapshot(accounts, owner, workspace):
    key = _key(accounts, owner, workspace)
    with _LOCK:
        job = _JOBS.get(key)
        if not job:
            return None
        result = deepcopy({k: v for k, v in job.items() if k not in ('stop', 'started')})
        result['elapsed_seconds'] = round(job.get('elapsed', monotonic() - job['started']), 1)
        return result


def stop(accounts, owner, workspace):
    key = _key(accounts, owner, workspace)
    with _LOCK:
        job = _JOBS.get(key)
        if job and job['status'] in _ACTIVE:
            job['stop'].set()
            job['status'] = 'stopping'


def forget(accounts, owner, workspace):
    key = _key(accounts, owner, workspace)
    with _LOCK:
        if key in _JOBS and _JOBS[key]['status'] in _ACTIVE:
            raise ValueError('Stop processing before removing upload diagnostics')
        _JOBS.pop(key, None)


def start(accounts, owner, workspace, files, *, demo=False, replace=False, engine=None, dev=False):
    key = _key(accounts, owner, workspace)
    if not files:
        raise ValueError('Choose files first')
    from pathlib import PureWindowsPath
    from src.ingestion.parser.config import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS
    if len(files) > 20:
        raise ValueError('Too many files')
    for name, content in files:
        if (not isinstance(name, str) or not name or name in ('.', '..') or
                '/' in name or '\\' in name or ':' in name or len(name) > 240 or
                PureWindowsPath(name).is_reserved() or any(ord(c) < 32 for c in name) or
                Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS or
                not isinstance(content, bytes) or not 0 < len(content) <= MAX_FILE_SIZE_MB * 1024 * 1024):
            raise ValueError('Invalid, empty, unsupported or oversized file')
    with _LOCK:
        if busy():
            raise ValueError('An upload is already processing. Wait or stop it before starting another.')
        # Keep only a bounded number of completed traces in this app process.
        for old in list(_JOBS)[:-15]:
            if _JOBS[old]['status'] not in _ACTIVE:
                del _JOBS[old]
        job = {'status': 'running', 'stage': 'Starting', 'reports': [], 'trace': None,
               'stop': Event(), 'started': monotonic(), 'error': None}
        _JOBS[key] = job
        thread = Thread(target=_worker, args=(job, accounts.path, owner, dict(workspace), files,
                        demo, replace, engine, dev), daemon=True, name='document-ingestion')
        try:
            thread.start()
        except BaseException:
            _JOBS.pop(key, None)
            raise


def _worker(job, account_path, owner, workspace, files, demo, replace, engine, dev):
    runtime = None
    trace = None
    def progress(event):
        with _LOCK:
            job['stage'] = f"{event['stage']}: {event['status']}" + (
                f" · {event['item']}" if event.get('item') is not None else '')
            if dev and trace is not None:
                job['trace'] = trace.export()
    try:
        accounts = AccountStore(account_path)
        # A session changing views cannot close this worker's runtime.
        runtime = create_runtime(demo=demo, user_id=owner, workspace_id=workspace['workspace_id'],
                                 account_store=accounts, engine=engine)
        with TemporaryDirectory(prefix='memory-graph-job-') as folder:
            for index, (name, content) in enumerate(files):
                with ingestion_control(job['stop']):
                    checkpoint()
                    directory = Path(folder) / str(index)
                    directory.mkdir()
                    path = directory / name
                    path.write_bytes(content)
                    with trace_run('ingestion', on_event=progress, metadata={'filename': name}) as trace:
                        report = runtime.ingestion.ingest_document(path, replace=replace)
                    with _LOCK:
                        job['reports'].append(report)
                        job['trace'] = trace.export() if dev else None
                    with runtime.graph_store.lock:
                        saved = runtime.graph_store.documents.get(report['doc_id'], {})
                        retained = saved.get('content_hash') == report.get('content_hash') and saved.get('status') in ('partial', 'complete')
                    if retained or report['status'] != 'failed':
                        accounts.record_document(owner, workspace['workspace_id'], report['doc_id'], name,
                            len(content), metadata=report, expected_namespace=workspace['storage_namespace'])
            with _LOCK:
                job['status'] = 'failed' if any(r['status'] == 'failed' for r in job['reports']) else 'completed'
    except IngestionStopped:
        with _LOCK:
            job['status'] = 'stopped'
    except Exception as exc:
        logging.getLogger(__name__).warning('Upload job failed (%s)', type(exc).__name__)
        with _LOCK:
            job['status'] = 'failed'
            job['error'] = 'Processing failed. Check model and storage services; saved documents are retained.'
    finally:
        if dev and trace is not None:
            with _LOCK:
                job['trace'] = trace.export()
            try:
                accounts.save_trace(owner, workspace['workspace_id'], 'ingestion', job['trace'],
                                    expected_namespace=workspace['storage_namespace'])
            except Exception:
                logging.getLogger(__name__).warning('Upload diagnostics could not be saved')
        if runtime:
            try:
                runtime.close()
            except Exception:
                logging.getLogger(__name__).warning('Could not close upload resources')
        with _LOCK:
            job['elapsed'] = monotonic() - job['started']
