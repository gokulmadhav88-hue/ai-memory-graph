"""Server-stored benchmark selection, report archives, and scoped cleanup."""
from pathlib import Path
from time import time
from uuid import uuid4
import io
import json
import re
import zipfile

from app import benchmark_jobs as jobs
from app.benchmark_report import report_html
from app.benchmark_storage import clear_namespace


def stored_bundle(root):
    root = Path(root)
    base = root / 'data' / 'benchmark_bundles'
    pointer = base / 'default.json'
    if pointer.exists():
        try:
            name = json.loads(pointer.read_text(encoding='utf-8'))['folder']
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError('Invalid stored benchmark selection; restore the verified bundle') from None
        if not isinstance(name, str) or not re.fullmatch(r'[0-9a-f]{20}', name):
            raise ValueError('Invalid stored benchmark selection')
        chosen = base / name
    else:
        options = sorted(p for p in base.glob('*') if p.is_dir() and (p / 'manifest.json').is_file())
        if len(options) == 1:
            chosen = options[0]
        elif (root / 'benchmark' / 'manifest.json').is_file():
            chosen = root / 'benchmark'
        else:
            raise ValueError('The prepared benchmark must be installed on the server by the developer')
    return chosen, *jobs.read_bundle(chosen)


def real_runs(root, *, owner_id=None):
    base = jobs.benchmark_base(root, owner_id)
    result = []
    for path in base.glob('*/status.json'):
        try:
            status = jobs.read_status(path, owner_id=owner_id)
            if status.get('demo') is False:
                result.append(path)
        except (ValueError, OSError):
            continue
    return sorted(result, key=lambda p: p.stat().st_mtime, reverse=True)


def run_label(root, bundle, *, owner_id=None, fresh=False):
    """Reuse a matching existing corpus; create a fresh session after cleanup."""
    base = jobs.benchmark_base(root, owner_id)
    expected = jobs.configuration(root, False)
    if owner_id is not None:
        expected['owner_key'] = jobs.owner_key(owner_id)
    expected['bundle'] = jobs.sha(Path(bundle) / 'manifest.json')
    for path in [] if fresh else real_runs(root, owner_id=owner_id):
        group = path.parent.name.split('-')[0]
        if (base / (group + '-cleanup.json')).exists():
            continue
        guard = base / (group + '-corpus.json')
        if not guard.exists():
            continue
        try:
            config = json.loads(guard.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if all(config.get(k) == value for k, value in expected.items()):
            return config['run_label']
    state = base / 'current-session.json'
    if state.exists() and not fresh:
        try:
            existing = json.loads(state.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            existing = {}
        if isinstance(existing, dict) and existing.get('configuration') == expected:
            return existing['label']
    label = 'cloud-test-' + uuid4().hex[:12]
    jobs.write_json(state, {'configuration': expected, 'label': label})
    return label


def selected_run(root, requested=None, *, owner_id=None):
    runs = real_runs(root, owner_id=owner_id)
    current = jobs.active_job()
    for path in runs:
        if path.parent.name == current:
            return path
    if requested is not None and Path(requested) in runs:
        return Path(requested)
    return runs[0] if runs else None


def save_report(folder):
    folder = Path(folder)
    status = json.loads((folder / 'status.json').read_text())
    if (folder / 'results.json').exists():
        saved = json.loads((folder / 'results.json').read_text())
        html = report_html(saved, status)
    else:
        html = '<!doctype html><meta charset="utf-8"><h1>Incomplete benchmark</h1><p>No question answers were saved.</p>'
    temp = folder / 'report.html.tmp'
    temp.write_text(html, encoding='utf-8')
    temp.replace(folder / 'report.html')
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
        allowed = ('status.json', 'results.json', 'summary.json', 'latest_trace.json', 'report.html')
        for name in allowed:
            path = folder / name
            if path.exists():
                archive.writestr(name, path.read_bytes())
        for kind in ('questions', 'passages'):
            for path in sorted((folder / kind).glob('*.json')):
                archive.writestr(kind + '/' + path.name, path.read_bytes())
    temp = folder / 'report.zip.tmp'
    temp.write_bytes(out.getvalue())
    temp.replace(folder / 'report.zip')
    return html, out.getvalue()


def clear_test_data(root, job_id, *, owner_id=None):
    if not isinstance(job_id, str) or not re.fullmatch(r'[0-9a-f]{20}-(pilot|heldout|all)-(core|lexical)', job_id):
        raise ValueError('Invalid benchmark run')
    base = jobs.benchmark_base(root, owner_id)
    folder = base / job_id
    group = job_id.split('-')[0]
    with jobs._LOCK:
        if jobs.active_job():
            raise ValueError('Pause or finish the running test before clearing data')
        status = jobs.read_status(folder / 'status.json', owner_id=owner_id)
        if status.get('demo') is not False:
            raise ValueError('This control clears real benchmark workspaces only')
        related = [p.parent for p in base.glob(group + '-*/status.json')]
        # Save reviewable reports before touching either database. Archives survive cleanup.
        for item in related:
            save_report(item)
        receipt = base / (group + '-cleanup.json')
        jobs.write_json(receipt, {'state': 'clearing', 'namespace': 'web_bench_' + group})
        try:
            result = clear_namespace('web_bench_' + group)
        except Exception as exc:
            jobs.write_json(receipt, {'state': 'retry_required', 'namespace': 'web_bench_' + group,
                                      'error': type(exc).__name__})
            raise ValueError('Cleanup did not finish in both databases. Retry Clear test data; reports are saved.') from None
        cleared_at = time()
        jobs.write_json(receipt, dict(result, state='cleared', cleared_at=cleared_at))
        for item in related:
            record = json.loads((item / 'status.json').read_text())
            record.update(storage_cleared_at=cleared_at)
            jobs.write_json(item / 'status.json', record)
        # Next click creates a new checkpoint namespace instead of returning old answers.
        (base / 'current-session.json').unlink(missing_ok=True)
        return result
