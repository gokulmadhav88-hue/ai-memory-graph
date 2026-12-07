"""Benchmark ownership, corrupt inputs, fresh runs and honest metric availability."""
import json
from threading import Event

import pytest

from app import benchmark_jobs as jobs
from app import benchmark_control as control
from eval.locomo_benchmark import metric_comparison, run_cases, score_pair
from verification.test_benchmark_ui import bundle_fixture


def test_owner_paths_are_opaque_and_saved_runs_are_not_cross_account(tmp_path):
    def record(owner, letter):
        jid = letter * 20 + '-all-core'
        path = jobs.benchmark_base(tmp_path, owner) / jid / 'status.json'
        jobs.write_json(path, {'job_id': jid, 'state': 'completed', 'demo': False,
                              'owner_key': jobs.owner_key(owner)})
        return path
    alice, bob = record('alice', 'a'), record('bob', 'b')
    assert alice.parent.parent != bob.parent.parent
    assert control.real_runs(tmp_path, owner_id='alice') == [alice]
    assert control.selected_run(tmp_path, bob, owner_id='alice') == alice
    assert not control.real_runs(tmp_path)
    with pytest.raises(ValueError, match='unavailable'):
        jobs.read_status(alice, owner_id='bob')
    # User-controlled identifiers never form filesystem path components.
    assert jobs.benchmark_base(tmp_path, '../../escape').is_relative_to(tmp_path)


def test_scoped_worker_pause_resume_and_same_label_never_share_other_owner(tmp_path, monkeypatch):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    bundle = bundle_fixture(tmp_path)
    entered, release = Event(), Event()
    original = jobs.create_runtime
    def delayed(**kwargs):
        entered.set()
        assert release.wait(5)
        return original(**kwargs)
    monkeypatch.setattr(jobs, 'create_runtime', delayed)
    path = jobs.start_job(tmp_path, bundle, True, 'all', False, 'same-label', owner_id='alice')
    assert entered.wait(5)
    with pytest.raises(ValueError, match='unavailable'):
        jobs.pause_job(path.parent.name, owner_id='bob')
    jobs.pause_job(path.parent.name, owner_id='alice')
    release.set()
    jobs._JOBS[path.parent.name]['thread'].join(10)
    assert jobs.read_status(path, owner_id='alice')['state'] == 'paused'
    jobs.start_job(tmp_path, bundle, True, 'all', False, 'same-label', owner_id='alice')
    jobs._JOBS[path.parent.name]['thread'].join(10)
    assert jobs.read_status(path, owner_id='alice')['state'] == 'completed'
    other = jobs.start_job(tmp_path, bundle, True, 'all', False, 'same-label', owner_id='bob')
    jobs._JOBS[other.parent.name]['thread'].join(10)
    assert other != path
    assert jobs.read_status(other, owner_id='bob')['questions_done'] == 3


def test_new_run_button_can_request_fresh_identity_and_corrupt_session_recovers(tmp_path):
    bundle = bundle_fixture(tmp_path)
    first = control.run_label(tmp_path, bundle, owner_id='alice')
    assert control.run_label(tmp_path, bundle, owner_id='alice') == first
    fresh = control.run_label(tmp_path, bundle, owner_id='alice', fresh=True)
    assert fresh != first
    session = jobs.benchmark_base(tmp_path, 'alice') / 'current-session.json'
    session.write_text('{broken', encoding='utf-8')
    assert control.run_label(tmp_path, bundle, owner_id='alice') not in (first, fresh)


def test_new_real_run_is_visible_before_worker_initialization(tmp_path, monkeypatch):
    source = bundle_fixture(tmp_path)
    waiting, release = Event(), Event()
    def delayed_worker(*args):
        waiting.set()
        assert release.wait(5)
    monkeypatch.setattr(jobs, '_worker', delayed_worker)
    path = jobs.start_job(tmp_path, source, False, 'all', False, 'startup', owner_id='alice')
    try:
        assert waiting.wait(5) and path.exists()
        assert jobs.read_status(path, owner_id='alice')['state'] == 'running'
        assert control.selected_run(tmp_path, path, owner_id='alice') == path
    finally:
        release.set()
        jobs._JOBS[path.parent.name]['thread'].join(10)
    assert jobs.read_status(path, owner_id='alice')['state'] == 'interrupted'


@pytest.mark.parametrize('bad_manifest', [[], None, {'questions': True}, {'questions': '3'}])
def test_malformed_manifest_is_a_safe_validation_error(tmp_path, bad_manifest):
    source = bundle_fixture(tmp_path)
    (source / 'manifest.json').write_text(json.dumps(bad_manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='manifest'):
        jobs.read_bundle(source)


@pytest.mark.parametrize('change', [lambda rows: rows.__setitem__(0, None),
                                   lambda rows: rows[0].update(reference=float('nan')),
                                   lambda rows: rows[0]['baseline_metrics'].update(f1=True)])
def test_malformed_cases_fail_without_provider_or_key_details(tmp_path, change):
    source = bundle_fixture(tmp_path)
    cases = [json.loads(line) for line in (source / 'cases.jsonl').read_text().splitlines()]
    change(cases)
    (source / 'cases.jsonl').write_text('\n'.join(json.dumps(row) for row in cases))
    manifest = json.loads((source / 'manifest.json').read_text())
    manifest['cases_sha256'] = jobs.sha(source / 'cases.jsonl')
    (source / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        jobs.read_bundle(source)


def test_failed_worker_does_not_display_arbitrary_provider_valueerror(tmp_path, monkeypatch):
    source = bundle_fixture(tmp_path)
    def fail(**kwargs):
        raise ValueError('secret-provider-value')
    monkeypatch.setattr(jobs, 'create_runtime', fail)
    path = jobs.start_job(tmp_path, source, False, 'all', False, 'failure', owner_id='alice')
    jobs._JOBS[path.parent.name]['thread'].join(10)
    status = jobs.read_status(path, owner_id='alice')
    assert status['state'] == 'failed'
    assert 'ValueError' in status['error'] and 'secret-provider-value' not in json.dumps(status)


def test_metric_comparison_keeps_all_baseline_keys_and_does_not_invent_missing_scores():
    rows = [{'metrics': {'f1': .5, 'exact_match': 0},
             'baseline_metrics': {'f1': .2, 'exact_match': 0, 'bert_f1': .8, 'sbert_similarity': -.1}}]
    by_name = {row['metric']: row for row in metric_comparison(rows)}
    assert by_name['f1']['current'] == .5 and by_name['f1']['baseline'] == .2
    assert by_name['bert_f1']['current'] is None and by_name['bert_f1']['status'] == 'not computed'
    assert by_name['sbert_similarity']['baseline'] == -.1
    rows.append({'metrics': {}, 'baseline_metrics': {'f1': .6}})
    assert next(row for row in metric_comparison(rows) if row['metric'] == 'f1')['current'] is None


def test_corrupt_checkpoint_and_malformed_model_answer_are_handled(tmp_path):
    source = bundle_fixture(tmp_path)
    cases = jobs.read_bundle(source)[1]
    path = tmp_path / 'results.json'
    path.write_text('{broken')
    class Malformed:
        def answer_question(self, question, **kwargs):
            assert kwargs == {'allow_external': False}
            assert isinstance(question, str)  # References never enter predictor input.
            return {'wrong_field': 'ignored'}
    with pytest.raises(ValueError, match='unreadable'):
        run_cases(cases, Malformed(), path, {})
    path.unlink()
    result = run_cases(cases, Malformed(), path, {})
    assert len(result['results']) == 3
    assert all(row['error'] == 'ValueError' and row['metrics']['f1'] == 0 for row in result['results'])
    result['results'].append(result['results'][0])
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='selected questions'):
        run_cases(cases, Malformed(), path, {})


def test_lexical_scorer_matches_original_metric_field_names(monkeypatch):
    nltk = pytest.importorskip('nltk')
    pytest.importorskip('rouge_score')
    monkeypatch.setattr(nltk, 'word_tokenize', lambda text: text.split())
    result = score_pair('Maya manages Atlas.', 'Maya manages Atlas.', lexical=True)
    assert set(result) == {'f1', 'exact_match', 'bleu1', 'bleu2', 'bleu3', 'bleu4',
                           'rouge1_f', 'rouge2_f', 'rougeL_f'}
    assert result['rouge1_f'] == result['rouge2_f'] == result['rougeL_f'] == 1
