"""Result fields retain the saved baseline schema without inventing metrics."""
import csv
import io
import math

from app.benchmark_view import metric_fields, result_csv


def test_metric_fields_keep_baseline_keys_and_uncomputed_values():
    rows = [{'metrics': {'f1': .5}, 'baseline_metrics': {'f1': .8, 'bert_f1': .9}},
            {'metrics': {'f1': 1.}, 'baseline_metrics': {'f1': .2, 'bert_f1': .8}}]
    keys = {'f1', 'bert_f1'}
    current = {row['metric']: row for row in metric_fields(rows, 'metrics', keys)}
    assert current['f1'] == {'metric': 'f1', 'mean': .75, 'std': .25, 'median': .75,
                             'min': .5, 'max': 1., 'count': 2, 'status': 'available'}
    assert current['bert_f1']['mean'] is None and current['bert_f1']['count'] == 0
    assert current['bert_f1']['status'] == 'not computed'
    baseline = {row['metric']: row for row in metric_fields(rows, 'baseline_metrics', keys)}
    assert math.isclose(baseline['bert_f1']['mean'], .85)


def test_incomplete_or_nonfinite_metrics_are_never_complete_scores():
    rows = [{'metrics': {'f1': 1., 'bad': float('nan')}}, {'metrics': {}}]
    fields = {row['metric']: row for row in metric_fields(rows, 'metrics')}
    assert fields['f1']['status'] == 'incomplete' and fields['f1']['mean'] is None
    assert fields['bad']['status'] == 'not computed'


def test_csv_exports_matching_metric_columns_and_escapes_text():
    rows = [{'case_id': '0', 'question': 'A, B?', 'prediction': 'x\ny',
             'metrics': {'f1': .5}, 'baseline_metrics': {'f1': 1., 'meteor': .8}}]
    exported = list(csv.DictReader(io.StringIO(result_csv(rows))))
    assert exported[0]['question'] == 'A, B?' and exported[0]['prediction'] == 'x\ny'
    assert exported[0]['current_f1'] == '0.5' and exported[0]['baseline_f1'] == '1.0'
    assert exported[0]['current_meteor'] == '' and exported[0]['baseline_meteor'] == '0.8'
