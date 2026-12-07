"""Persistent benchmark checkpoints with one background worker per app process.

Workers never call Streamlit. Offline preview is scripted, never a real-model score.
"""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import RLock, Thread, Event
from time import time, sleep
from uuid import uuid4
import hashlib
import io
import json
import math
import os
import logging
import re
import zipfile

from eval.locomo_benchmark import sha, run_cases, summarize, installed_model_digests
from src.runtime import create_runtime
from src.tracing import trace_run

_LOCK = RLock()
_JOBS = {}


def owner_key(owner_id):
    if owner_id is None:
        return None
    if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 128:
        raise ValueError('A valid benchmark account is required')
    return hashlib.sha256(owner_id.encode()).hexdigest()[:24]


def benchmark_base(root, owner_id=None):
    key = owner_key(owner_id)
    base = Path(root) / 'data' / 'evaluation'
    return base / 'web_benchmarks' / key if key else base / 'web_benchmarks'


class BenchmarkError(ValueError):
    """A bounded local validation message safe to display to the account owner."""


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep atomic temporary names short enough for Windows' common path limit.
    temp = path.with_name('.' + uuid4().hex[:12] + '.tmp')
    with _LOCK:
        try:
            temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
            for attempt in range(10):
                try:
                    temp.replace(path)
                    break
                except PermissionError:
                    # Windows can briefly hold a reader open during atomic replacement.
                    if attempt == 9:
                        raise
                    sleep(0.02)
        finally:
            temp.unlink(missing_ok=True)


def read_bundle(folder):
    try:
        return _read_bundle(folder)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        raise ValueError('Benchmark files are missing, unreadable or malformed; restore the verified bundle') from None


def _read_bundle(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or type(manifest.get('questions')) is not int:
        raise ValueError('Invalid benchmark manifest')
    if sha(folder / 'cases.jsonl') != manifest['cases_sha256']:
        raise ValueError('Question file does not match its manifest')
    cases = [json.loads(line) for line in (folder / 'cases.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if not 1 <= len(cases) <= 1000 or len(cases) != manifest['questions']:
        raise ValueError('Bundle must contain 1..1000 questions matching its manifest')
    ids = set()
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get('case_id'), str) or not case['case_id'] or case['case_id'] in ids or
                not isinstance(case.get('question'), str) or not 0 < len(case['question']) <= 2000 or
                type(case.get('category')) is not int or not 1 <= case['category'] <= 5 or
                case.get('split') not in ('pilot', 'heldout')):
            raise ValueError('Invalid or duplicate question in benchmark bundle')
        ids.add(case['case_id'])
        for key in ('f1', 'exact_match'):
            value = case.get('baseline_metrics', {}).get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Baseline scores must be finite values from 0 to 1')
        if type(case.get('reference')) not in (str, int, float) or (isinstance(case['reference'], float) and not math.isfinite(case['reference'])):
            raise ValueError('Each benchmark question needs an evaluation reference')
    if len(manifest.get('sample_ids', [])) != 1 or any(c['sample_id'] != manifest['sample_ids'][0] for c in cases):
        raise ValueError('Use one conversation sample per bundle')
    documents = manifest['document_sha256']
    if not isinstance(documents, dict) or not 1 <= len(documents) <= 1000:
        raise ValueError('Invalid passage list')
    for name, digest in documents.items():
        if not isinstance(name, str) or Path(name).name != name or '/' in name or '\\' in name or ':' in name or not name.endswith('.txt'):
            raise ValueError('Invalid passage filename')
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('Invalid passage checksum')
        target = folder / 'documents' / name
        if target.is_symlink() or target.resolve().parent != (folder / 'documents').resolve():
            raise ValueError('Invalid passage path')
        if sha(folder / 'documents' / name) != digest:
            raise ValueError('Passage does not match its manifest')
    return manifest, cases


def install_bundle(blob, destination):
    if len(blob) > 20 * 1024 * 1024:
        raise ValueError('Benchmark ZIP exceeds 20 MB')
    digest = hashlib.sha256(blob).hexdigest()
    target = Path(destination) / digest[:20]
    if target.exists():
        read_bundle(target)
        return target
    Path(destination).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix='loading-') as temp:
        stage = Path(temp)
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            members = archive.infolist()
            if len(members) > 2000 or sum(m.file_size for m in members) > 50 * 1024 * 1024:
                raise ValueError('Benchmark archive exceeds extraction limits')
            names = set()
            for member in members:
                path = PurePosixPath(member.filename)
                if (path.is_absolute() or '..' in path.parts or '\\' in member.filename or
                        ':' in member.filename or not path.parts or path.parts[0] != 'benchmark' or
                        member.filename in names or (member.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError('Unsafe or duplicate path in benchmark archive')
                names.add(member.filename)
                if member.is_dir():
                    continue
                if path.suffix not in ('.json', '.jsonl', '.txt') or len(path.parts) < 2:
                    raise ValueError('Unexpected file in benchmark archive')
                rel = Path(*path.parts[1:])
                content = archive.read(member)
                output = stage / rel
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(content)
        read_bundle(stage)
        try:
            stage.rename(target)
        except FileExistsError:
            read_bundle(target)
    return target


def active_job():
    with _LOCK:
        return next((jid for jid, item in _JOBS.items() if item['thread'].is_alive()), None)


def pause_job(jid, *, owner_id=None):
    with _LOCK:
        if jid in _JOBS:
            if _JOBS[jid].get('owner_key') != owner_key(owner_id):
                raise ValueError('Benchmark run is unavailable for this account')
            _JOBS[jid]['stop'].set()


def read_status(path, *, owner_id=None):
    path = Path(path)
    with _LOCK:
        try:
            status = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(status, dict) or not re.fullmatch(r'[0-9a-f]{20}-(pilot|heldout|all)-(core|lexical)', status.get('job_id', '')):
                raise ValueError('Invalid run identity')
            if status.get('owner_key') != owner_key(owner_id):
                raise ValueError('Benchmark run is unavailable for this account')
            if status.get('state') not in ('running', 'completed', 'paused', 'interrupted', 'failed'):
                raise ValueError('Invalid run state')
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, AttributeError):
            raise ValueError('Benchmark progress is unreadable; saved answer files are retained') from None
        if status.get('state') == 'running' and not (_JOBS.get(status['job_id']) and _JOBS[status['job_id']]['thread'].is_alive()):
            status['state'] = 'interrupted'
    return status


def configuration(root, demo):
    source = Path(root) / 'src'
    fingerprint = hashlib.sha256(b''.join(p.relative_to(source).as_posix().encode() + b'\0' +
        hashlib.sha256(p.read_bytes()).digest() for p in sorted(source.rglob('*.py')))).hexdigest()
    return {'demo': demo, 'source_sha256': fingerprint,
            'scoring_protocol': 'set-token-overlap-v1-lexical-expanded-v2',
            'models': {a: os.getenv(a.upper() + '_MODEL') or os.getenv('LLM_MODEL', 'not configured')
                       for a in ('query', 'extraction', 'graph', 'reasoning', 'critic')},
            'providers': {a: os.getenv(a.upper() + '_PROVIDER') or os.getenv('LLM_PROVIDER', 'openai')
                          for a in ('query', 'extraction', 'graph', 'reasoning', 'critic')},
            'settings': {k: os.getenv(k, '') for k in ('QUERY_PROFILE', 'QUERY_TIMEOUT_SECONDS',
                'QUERY_MAX_RETRIES', 'OLLAMA_NUM_CTX', 'PIPELINE_ENGINE', 'RETRIEVAL_TOP_K',
                'RETRIEVAL_GRAPH_DEPTH', 'RETRIEVAL_MIN_SCORE', 'RETRIEVAL_MAX_GRAPH_FACTS',
                'OLLAMA_EXTRACTION_SCHEMA')}}


def start_job(root, bundle, demo, split, lexical, label, *, owner_id=None):
    if type(demo) is not bool or type(lexical) is not bool or split not in ('pilot', 'heldout', 'all'):
        raise ValueError('Invalid benchmark mode or question selection')
    if not isinstance(label, str) or not label.strip() or len(label) > 80:
        raise ValueError('Use a benchmark run name of 1 to 80 characters')
    manifest, cases = read_bundle(bundle)
    selected = [c for c in cases if split == 'all' or c['split'] == split]
    if not selected:
        raise ValueError('No questions in this selection')
    config = configuration(root, demo)
    if owner_id is not None:
        config['owner_key'] = owner_key(owner_id)
    config.update(bundle=sha(Path(bundle) / 'manifest.json'), run_label=label[:80])
    group = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    jid = group + '-' + split + ('-lexical' if lexical else '-core')
    folder = benchmark_base(root, owner_id) / jid
    with _LOCK:
        if active_job():
            raise ValueError('A benchmark is already running. Pause it before starting another.')
        stop = Event()
        status = {'job_id': jid, 'state': 'running', 'phase': 'Preparing', 'demo': demo,
                  'owner_key': config.get('owner_key'), 'questions_total': len(selected),
                  'questions_done': 0, 'documents_done': 0,
                  'documents_total': len(manifest['document_sha256']), 'started_at': time(),
                  'run_label': config['run_label']}
        # The UI may rerun before the worker is scheduled. Make its progress
        # record discoverable before returning the newly selected run path.
        write_json(folder / 'status.json', status)
        thread = Thread(target=_worker, args=(root, Path(bundle), manifest, selected, config,
                        group, jid, folder, demo, lexical, stop, status), daemon=True, name='benchmark-worker')
        _JOBS[jid] = {'thread': thread, 'stop': stop, 'owner_key': owner_key(owner_id)}
        try:
            thread.start()
        except Exception:
            _JOBS.pop(jid, None)
            write_json(folder / 'status.json', dict(status, state='failed', finished_at=time(),
                       error='The benchmark worker could not start; retry when the server is ready.'))
            raise ValueError('The benchmark worker could not start; retry when the server is ready') from None
    return folder / 'status.json'


def _worker(root, bundle, manifest, cases, config, group, jid, folder, demo, lexical, stop, status):
    def update(**fields):
        status.update(fields)
        write_json(folder / 'status.json', status)
    last_observation = [0.0]
    def observe(event):
        # Offline preview can emit hundreds of stages in seconds. Avoid turning
        # every observation into a disk write; answer checkpoints remain per item.
        if event['status'] == 'started' and time() - last_observation[0] >= 0.5:
            last_observation[0] = time()
            update(stage=event['stage'], model_agent=event['payload'].get('agent'))
    try:
        update()
        namespace = 'web_bench_' + group
        with create_runtime(demo=demo, data_path=Path(root) / 'data' / 'evaluation' / 'preview_stores' / group,
                            graph_id=namespace, collection_name=namespace) as runtime:
            config = dict(config, digests={} if demo else installed_model_digests(runtime.clients))
            guard = folder.parent / (group + '-corpus.json')
            if guard.exists() and json.loads(guard.read_text()) != config:
                raise BenchmarkError('Model artifact changed; choose a new run name')
            write_json(guard, config)
            for index, name in enumerate(sorted(manifest['document_sha256'])):
                if stop.is_set():
                    update(state='paused'); return
                update(phase='Reading passages', current_item=name)
                with trace_run('ingestion', on_event=observe, metadata={'mode': 'scripted_demo' if demo else 'configured_model'}) as recorder:
                    report = runtime.ingestion.ingest_document(bundle / 'documents' / name)
                write_json(folder / 'latest_trace.json', recorder.export())
                write_json(folder / 'passages' / (hashlib.sha256(name.encode()).hexdigest()[:24] + '.json'), recorder.export())
                if report['status'] == 'failed' or report.get('index_errors') or report.get('vector_pending'):
                    raise BenchmarkError('Passage ingestion incomplete; inspect the latest trace')
                update(documents_done=index + 1)
            identity = dict(config, selection=[case['case_id'] for case in cases], lexical=lexical)
            current_trace = [None]
            class TracedPipeline:
                def answer_question(self, question, *, allow_external):
                    update(phase='Answering questions', current_item=question)
                    current_trace[0] = None
                    recorder = None
                    try:
                        with trace_run('question', on_event=observe, metadata={'mode': 'scripted_demo' if demo else 'configured_model'}) as recorder:
                            return runtime.query.answer_question(question, allow_external=False)
                    finally:
                        if recorder is not None:
                            current_trace[0] = recorder.export()
                            write_json(folder / 'latest_trace.json', current_trace[0])
            def progress(saved, case):
                if current_trace[0] is not None:
                    from app.benchmark_report import question_trace_name
                    write_json(folder / 'questions' / question_trace_name(case['case_id']), current_trace[0])
                update(questions_done=len(saved['results']))
                tail = saved['results'][-3:]
                if len(tail) == 3 and all(r['error'] for r in tail):
                    raise BenchmarkError('Three consecutive question errors; fix the service before resuming')
            saved = run_cases(cases, TracedPipeline(), folder / 'results.json', identity,
                              lexical=lexical, on_progress=progress, stop_requested=stop.is_set)
            write_json(folder / 'summary.json', summarize(saved))
            update(questions_done=len(saved['results']), phase='Finished', finished_at=time(),
                   state='completed' if len(saved['results']) == len(cases) else 'paused')
    except Exception as exc:
        # Known local validation errors are safe; arbitrary provider exception strings are not.
        logging.getLogger(__name__).warning('Benchmark stopped (%s)', type(exc).__name__)
        try:
            update(state='failed', finished_at=time(), error=str(exc) if isinstance(exc, BenchmarkError)
                   else f'Benchmark stopped ({type(exc).__name__}); check the configured services and saved files.')
        except OSError:
            # A full/unavailable disk cannot record its own failure. The dead
            # worker is reported as interrupted by read_status on reconnect.
            logging.getLogger(__name__).error('Benchmark failure status could not be saved')
