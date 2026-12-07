import json
from pathlib import Path
import pytest

from eval.locomo_benchmark import prepare, run_cases, score_pair, summarize


def test_score_matches_baseline_set_token_definition():
    assert score_pair('Maya Maya.', 'Maya')['f1'] == 1
    assert score_pair('Maya manages Atlas.', 'Maya')['f1'] == 0.5
    assert score_pair('', '') == {'f1': 0.0, 'exact_match': 0}
    assert score_pair('MAYA', 'maya')['exact_match'] == 1


def test_prepare_separates_references_from_ingestion(tmp_path):
    dataset = [{'conversation': {'session_1_date_time': 'May 2023',
                'session_1': [{'speaker': 'Maya', 'dia_id': 'D1:1', 'text': 'Atlas is managed by Maya.'}]},
                'qa': [{'question': 'Who manages Atlas?', 'answer': 'Maya', 'category': 4}]}]
    results = {'model': 'qwen2.5:3b', 'aggregate_metrics': {'overall': {}}, 'individual_results': [
        {'sample_id': 0, 'question': 'Who manages Atlas?', 'reference': 'Maya',
         'prediction': 'Maya', 'category': 4, 'metrics': score_pair('Maya', 'Maya')}]}
    a, b = tmp_path / 'dataset.json', tmp_path / 'baseline.json'
    a.write_text(json.dumps(dataset)); b.write_text(json.dumps(results))
    dest = tmp_path / 'bundle'
    assert prepare(a, b, dest)['questions'] == 1
    content = next((dest / 'documents').glob('*.txt')).read_text()
    assert 'Who manages Atlas?' not in content and 'Dialogue ID: D1:1' in content
    assert 'reference' not in content and 'baseline_prediction' not in content
    with pytest.raises(ValueError, match='empty output'):
        prepare(a, b, dest)


def test_checkpoint_resumes_and_rejects_changed_configuration(tmp_path):
    calls = []
    class Pipeline:
        def answer_question(self, question, *, allow_external):
            assert question == 'Who manages Atlas?' and not allow_external
            calls.append(question)
            return {'answer_text': 'Maya [E1]', 'insufficient_evidence': False}
    cases = [{'case_id': '0000', 'sample_id': 0, 'question': 'Who manages Atlas?',
              'reference': 'Maya', 'category': 4, 'baseline_metrics': score_pair('Maya', 'Maya')}]
    path = tmp_path / 'checkpoint.json'
    saved = run_cases(cases, Pipeline(), path, {'model': 'qwen2.5:3b'})
    assert saved['results'][0]['metrics']['f1'] == 1
    assert saved['results'][0]['prediction'] == 'Maya [E1]'
    run_cases(cases, Pipeline(), path, {'model': 'qwen2.5:3b'})
    assert len(calls) == 1
    with pytest.raises(ValueError, match='configuration changed'):
        run_cases(cases, Pipeline(), path, {'model': 'different'})
    assert summarize(saved)['groups']['non_adversarial']['count'] == 1


def test_failures_remain_in_evaluation_denominator(tmp_path):
    class Broken:
        def answer_question(self, *a, **k):
            raise RuntimeError('sensitive-content')
    case = {'case_id': 'x', 'sample_id': 0, 'category': 5, 'question': 'Unknown?',
            'reference': 'foil', 'baseline_metrics': {'f1': 0, 'exact_match': 0}}
    saved = run_cases([case], Broken(), tmp_path / 'checkpoint.json', {})
    report = summarize(saved)
    assert report['completed'] == 1 and report['errors'] == 1
    assert report['groups']['legacy_all']['new_percent']['f1'] == 0
    assert 'sensitive-content' not in json.dumps(saved)
