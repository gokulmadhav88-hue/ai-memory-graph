import json
import zipfile
import io

import pytest

from app import benchmark_jobs as jobs
from app import benchmark_control as control
from app.benchmark_report import report_html, evidence_dot
from app.benchmark_storage import clear_namespace


def recorded_run(tmp_path):
    group = 'a' * 20
    folder = tmp_path / 'data/evaluation/web_benchmarks' / (group + '-pilot-core')
    folder.mkdir(parents=True)
    status = {'job_id': folder.name, 'state': 'completed', 'phase': 'Finished', 'demo': False,
              'questions_done': 1, 'questions_total': 1, 'documents_done': 1, 'run_label': 'first'}
    row = {'case_id': '0000', 'category': 4, 'question': '<script>alert(1)</script>',
           'prediction': 'Maya', 'reference': 'Maya', 'error': None, 'latency_seconds': 2,
           'insufficient_evidence': False, 'metrics': {'f1': 1, 'exact_match': 1},
           'baseline_metrics': {'f1': .5, 'exact_match': 0}, 'evidence': [
               {'subject': 'Atlas', 'relation': 'MANAGED_BY', 'object': 'Maya'}]}
    jobs.write_json(folder / 'status.json', status)
    jobs.write_json(folder / 'results.json', {'identity': {'demo': False}, 'results': [row]})
    return folder, status


def test_clear_preserves_downloads_only_targets_named_scope_and_next_run_is_fresh(tmp_path, monkeypatch):
    folder, status = recorded_run(tmp_path)
    original = (folder / 'results.json').read_bytes()
    calls = []
    monkeypatch.setattr(control, 'clear_namespace', lambda scope: calls.append(scope) or
                        {'namespace': scope, 'neo4j_nodes_remaining': 0, 'chroma_records_remaining': 0})
    monkeypatch.setattr(jobs, 'active_job', lambda: None)
    control.clear_test_data(tmp_path, folder.name)
    assert calls == ['web_bench_' + 'a' * 20]
    assert (folder / 'results.json').read_bytes() == original
    assert json.loads((folder / 'status.json').read_text())['storage_cleared_at']
    with zipfile.ZipFile(folder / 'report.zip') as archive:
        assert archive.read('results.json') == original
        assert 'report.html' in archive.namelist()
    assert 'clear' in (folder.parent / ('a' * 20 + '-cleanup.json')).read_text()


def test_clear_blocks_active_work_and_records_retry_after_partial_failure(tmp_path, monkeypatch):
    folder, status = recorded_run(tmp_path)
    monkeypatch.setattr(jobs, 'active_job', lambda: 'busy')
    monkeypatch.setattr(control, 'clear_namespace', lambda scope: pytest.fail('must not clear during work'))
    with pytest.raises(ValueError, match='Pause or finish'):
        control.clear_test_data(tmp_path, folder.name)
    monkeypatch.setattr(jobs, 'active_job', lambda: None)
    def failure(scope):
        raise RuntimeError('provider detail must not leak')
    monkeypatch.setattr(control, 'clear_namespace', failure)
    with pytest.raises(ValueError, match='Retry Clear test data'):
        control.clear_test_data(tmp_path, folder.name)
    assert (folder / 'report.zip').exists()
    assert not json.loads((folder / 'status.json').read_text()).get('storage_cleared_at')
    receipt = json.loads((folder.parent / ('a' * 20 + '-cleanup.json')).read_text())
    assert receipt['state'] == 'retry_required' and 'provider detail' not in str(receipt)
    for name in ('aws_memory_graph', '../../escape', 'web_bench_other'):
        with pytest.raises(ValueError):
            clear_namespace(name)


def test_reports_escape_content_label_subset_and_include_real_graph_evidence(tmp_path):
    folder, status = recorded_run(tmp_path)
    saved = json.loads((folder / 'results.json').read_text())
    report = report_html(saved, status)
    assert '<script>' not in report and '&lt;script&gt;' in report
    assert '100.00%' in report and 'saved baseline has a scoring issue' in report
    assert 'MANAGED_BY' in report and 'Standard deviation' in report
    assert 'Atlas' in evidence_dot(saved['results'][0]['evidence'])
    assert evidence_dot([{'text': 'Only a text passage'}]) is None


def test_run_selection_follows_real_active_job_and_cleanup_starts_new_session(tmp_path, monkeypatch):
    folder, status = recorded_run(tmp_path)
    preview = folder.parent / ('b' * 20 + '-all-core')
    jobs.write_json(preview / 'status.json', dict(status, job_id=preview.name, demo=True))
    monkeypatch.setattr(jobs, 'active_job', lambda: folder.name)
    assert control.selected_run(tmp_path, preview / 'status.json') == folder / 'status.json'
    bundle = tmp_path / 'bundle'
    jobs.write_json(bundle / 'manifest.json', {})
    expected = jobs.configuration(tmp_path, False)
    expected.update(bundle=jobs.sha(bundle / 'manifest.json'), run_label='first')
    jobs.write_json(folder.parent / ('a' * 20 + '-corpus.json'), expected)
    assert control.run_label(tmp_path, bundle) == 'first'
    jobs.write_json(folder.parent / ('a' * 20 + '-cleanup.json'), {'state': 'cleared'})
    new = control.run_label(tmp_path, bundle)
    assert new != 'first' and control.run_label(tmp_path, bundle) == new
