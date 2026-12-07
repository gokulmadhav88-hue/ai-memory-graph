"""Benchmark controls in the same web app as document upload and chat."""
from pathlib import Path
import csv
import io
import json
import logging
import math
from statistics import mean, median, pstdev
from time import time

from app.benchmark_jobs import start_job, pause_job, read_status, active_job


def lexical_available():
    try:
        import nltk
        import rouge_score
        nltk.data.find('tokenizers/punkt_tab/english/')
        return True
    except (ImportError, LookupError):
        return False


def result_csv(rows):
    out = io.StringIO()
    keys = sorted({key for row in rows for field in ('metrics', 'baseline_metrics')
                   for key in row.get(field, {})})
    fields = ['case_id', 'category', 'question', 'reference', 'prediction',
              'latency_seconds', 'insufficient_evidence', 'error']
    fields += [prefix + key for key in keys for prefix in ('current_', 'baseline_')]
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows({**row, **{prefix + key: row.get(field, {}).get(key)
                      for key in keys for prefix, field in
                      (('current_', 'metrics'), ('baseline_', 'baseline_metrics'))}} for row in rows)
    return out.getvalue()


def metric_fields(rows, field, keys=None):
    """Use the original baseline summary schema, retaining unavailable fields."""
    keys = sorted(keys or {key for row in rows for key in row.get(field, {})})
    output = []
    for key in keys:
        values = [row.get(field, {}).get(key) for row in rows]
        values = [value for value in values if isinstance(value, (int, float))
                  and not isinstance(value, bool) and math.isfinite(value)]
        complete = len(values) == len(rows) and bool(values)
        output.append({'metric': key, 'mean': mean(values) if complete else None,
            'std': pstdev(values) if complete else None, 'median': median(values) if complete else None,
            'min': min(values) if complete else None, 'max': max(values) if complete else None,
            'count': len(values), 'status': 'available' if complete else 'not computed' if not values else 'incomplete'})
    return output


def show_baseline(st, manifest, cases):
    st.subheader('Saved baseline')
    st.caption(f"Model: {manifest.get('baseline_model', 'Not recorded')} · {len(cases)} questions. Saved results, not a new run.")
    st.dataframe(metric_fields(cases, 'baseline_metrics'), hide_index=True)
    st.caption('Raw metric values use the original mean, std, median, min, max and count fields. '
               'Category 5 uses the legacy adversarial reference protocol; compare it separately.')
    st.download_button('Download saved baseline', json.dumps({'manifest': manifest, 'cases': cases}, indent=2),
                       file_name='saved-baseline.json', mime='application/json', key='baseline-download')


def show_dataset(st, chosen, manifest, cases):
    st.subheader('Passages and questions')
    st.caption('These exact passages are ingested. Reference answers and saved predictions are evaluation-only.')
    passage = st.selectbox('Passage', list(sorted(manifest['document_sha256'])), index=None,
                           placeholder='Choose a stored passage')
    if passage:
        st.text((chosen / 'documents' / passage).read_text(encoding='utf-8'))
    case_id = st.selectbox('Question', [case['case_id'] for case in cases], index=None,
        format_func=lambda value: next(f"{case['case_id']} · {case['question']}" for case in cases if case['case_id'] == value),
        placeholder='Choose a benchmark question')
    if case_id is not None:
        case = next(case for case in cases if case['case_id'] == case_id)
        st.write(case['question'])
        with st.expander('Saved reference and baseline answer'):
            st.write({'reference': case['reference'], 'baseline_prediction': case.get('baseline_prediction'),
                      'category': case['category'], 'baseline_metrics': case['baseline_metrics']})


def show_results(st, folder, status):
    checkpoint = folder / 'results.json'
    if not checkpoint.exists():
        return
    saved = json.loads(checkpoint.read_text(encoding='utf-8'))
    rows = saved['results']
    if status['demo']:
        st.warning('SCRIPTED PREVIEW — no real LLM. These answers and timings are not research results.')
    elif (folder / 'summary.json').exists():
        summary = json.loads((folder / 'summary.json').read_text())
        group = summary['groups']['non_adversarial']
        st.subheader('Measured results')
        st.caption(f"{group['count']} non-adversarial questions completed. Compare the same subset in both systems.")
        from eval.locomo_benchmark import metric_comparison
        comparisons = metric_comparison([row for row in rows if row['category'] != 5])
        if comparisons:
            st.dataframe(comparisons, hide_index=True)
        st.write(f"Errors: {summary['errors']} · Median question time: {summary['median_latency_seconds']:.2f}s")
        rate = summary.get('adversarial_abstention_rate')
        if rate is not None:
            st.write(f'Adversarial abstention: {rate:.1%}')
        st.caption('The local baseline has an adversarial-reference scoring issue. Legacy all-question overlap is in the JSON; it is not corrected adversarial accuracy.')
        st.caption('Comparison uses raw metric values on the same completed non-adversarial questions. '
                   'Not computed means that metric was not measured in this run, not a zero score.')
        with st.expander('Result fields matching the baseline'):
            keys = {key for row in rows for field in ('metrics', 'baseline_metrics') for key in row.get(field, {})}
            st.write('This run')
            st.dataframe(metric_fields(rows, 'metrics', keys), hide_index=True)
            st.write('Saved baseline on the same questions')
            st.dataframe(metric_fields(rows, 'baseline_metrics', keys), hide_index=True)
    visible = rows[-20:] if status['state'] == 'running' else rows
    if len(visible) < len(rows):
        st.caption('Showing the latest 20 answers while running. Downloads contain all saved answers.')
    st.dataframe([{k: str(r.get(k)) if k == 'reference' else r.get(k) for k in ('case_id', 'category', 'question', 'prediction',
                    'reference', 'latency_seconds', 'insufficient_evidence', 'error')} for r in visible], hide_index=True)
    st.download_button('Download answers and scores (JSON)', json.dumps(saved, indent=2),
                       file_name='scripted-preview.json' if status['demo'] else 'benchmark-results.json',
                       mime='application/json', key='bench-json-' + status['job_id'])
    st.download_button('Download answers (CSV)', result_csv(rows), file_name='benchmark-answers.csv',
                       mime='text/csv', key='bench-csv-' + status['job_id'])
    if status['state'] != 'running':
        from app.benchmark_control import save_report
        html, archive = save_report(folder)
        st.download_button('Download results report', html, file_name='graphbot-results.html',
                           mime='text/html', key='bench-report-' + status['job_id'])
        st.download_button('Download complete results file', archive, file_name='graphbot-results.zip',
                           mime='application/zip', key='bench-archive-' + status['job_id'])
    if rows:
        with st.expander('Show a question and its graph evidence'):
            row = st.selectbox('Question result', rows, format_func=lambda r: r['question'],
                               key='bench-question-' + status['job_id'])
            st.write(row['prediction'])
            from app.benchmark_report import evidence_dot
            graph = evidence_dot(row.get('evidence', []))
            if graph:
                st.graphviz_chart(graph, width='stretch')
                st.caption('Cited graph facts used for this answer; this is a retrieved part of the document graph.')
            else:
                st.caption('No graph facts were recorded for this answer. This does not mean the full document graph is empty.')
            st.json({'sources': row.get('sources', []), 'evidence': row.get('evidence', [])})
            from app.benchmark_report import question_trace_name
            trace_file = folder / 'questions' / question_trace_name(row['case_id'])
            if trace_file.exists():
                from app.pipeline_view import show_trace
                show_trace(st, json.loads(trace_file.read_text()), include_download=False)


def show_benchmark(st, root, *, owner_id=None):
    root = Path(root)
    st.header('Benchmark comparison')
    st.write('Inspect the saved baseline, then run the same questions on the same passages.')
    from app.benchmark_control import stored_bundle, run_label, selected_run
    try:
        chosen, manifest, cases = stored_bundle(root)
    except (ValueError, OSError, KeyError, TypeError):
        st.error('The benchmark bundle is unavailable on the server. Ask the developer to restore the stored bundle.')
        return
    cols = st.columns(2)
    cols[0].metric('Questions', len(cases))
    cols[1].metric('Passages', len(manifest['document_sha256']))
    st.caption('The stored subset contains 199 questions from 19 passages when using the original bundle; '
               'it is not 200 separate passages or the full paper benchmark.')
    view = st.radio('Benchmark view', ['Compare results', 'Saved baseline', 'Passages and questions'], horizontal=True)
    if view == 'Saved baseline':
        try:
            show_baseline(st, manifest, cases)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning('Baseline display failed (%s)', type(exc).__name__)
            st.error('Saved baseline data could not be displayed. Restore the verified bundle and retry.')
        return
    if view == 'Passages and questions':
        try:
            show_dataset(st, chosen, manifest, cases)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning('Benchmark dataset display failed (%s)', type(exc).__name__)
            st.error('The selected passage or question is unavailable. Restore the verified bundle and retry.')
        return
    st.caption('Web search is disabled. Both systems are compared on exactly the same questions and references. '
               'A full real-model run can take hours on a small CPU server.')
    lexical = lexical_available()
    if not lexical:
        st.caption('Only F1 and exact match are available until the optional lexical scorer and tokenizer are installed. '
                   'Other fields remain visible as not computed.')
    busy = active_job()
    if st.button(f'Run same {len(cases)} questions', disabled=bool(busy), type='primary'):
        try:
            label = run_label(root, chosen, owner_id=owner_id, fresh=True)
            path = start_job(root, chosen, False, 'all', lexical, label, owner_id=owner_id)
            st.session_state['benchmark_status_path'] = str(path)
            st.rerun()
        except Exception as exc:
            logging.getLogger(__name__).warning('Benchmark start failed (%s)', type(exc).__name__)
            st.error('Could not start the benchmark. Check the stored bundle, model and database services.')
    try:
        path = selected_run(root, st.session_state.get('benchmark_status_path'), owner_id=owner_id)
    except (OSError, ValueError, KeyError, TypeError):
        st.error('Saved benchmark metadata could not be read. Existing result files were kept.')
        return
    if path is None:
        st.info('Run the benchmark to produce a new result. Saved baseline results are available in the other view.')
        return
    st.session_state['benchmark_status_path'] = str(path)

    def render_progress():
        path = Path(st.session_state['benchmark_status_path'])
        if not path.exists():
            st.info('Starting benchmark…')
            return
        status = read_status(path, owner_id=owner_id)
        st.subheader('Run progress')
        st.caption('Real cloud test')
        phases = {'Reading passages': 'Reading documents and building the graph',
                  'Answering questions': 'Answering questions', 'Finished': 'Test finished',
                  'Preparing': 'Starting the test'}
        states = {'running': 'In progress', 'completed': 'Complete', 'paused': 'Paused',
                  'interrupted': 'Stopped — click Run to continue', 'failed': 'Stopped because of a problem'}
        st.write(f"{phases.get(status['phase'], status['phase'])} · {states.get(status['state'], status['state'])}")
        st.progress(min(1.0, status['questions_done'] / max(1, status['questions_total'])),
                    text=f"{status['questions_done']} / {status['questions_total']} questions saved")
        st.caption(f"Documents ready: {status['documents_done']} / {status['documents_total']}")
        st.caption(f"Elapsed: {max(0, (status.get('finished_at') or time()) - status['started_at']):.0f} seconds")
        if status.get('current_item'):
            st.write(status['current_item'])
        if status['state'] == 'running':
            if st.button('Pause test', key='pause-' + status['job_id']):
                pause_job(status['job_id'], owner_id=owner_id)
                st.info('Pause requested. The current document or answer will finish first.')
        elif status['state'] in ('paused', 'interrupted', 'failed'):
            if st.button('Resume saved run', disabled=bool(active_job()), key='resume-' + status['job_id']):
                try:
                    identity_file = path.parent / 'results.json'
                    saved_identity = json.loads(identity_file.read_text())['identity'] if identity_file.exists() else {}
                    run_lexical = saved_identity.get('lexical', status['job_id'].endswith('-lexical'))
                    resumed = start_job(root, chosen, False, status['job_id'].split('-')[-2], run_lexical,
                        status['run_label'], owner_id=owner_id)
                    st.session_state['benchmark_status_path'] = str(resumed)
                    st.rerun()
                except Exception as exc:
                    logging.getLogger(__name__).warning('Benchmark resume failed (%s)', type(exc).__name__)
                    st.error('Could not resume this run. Check services or start a new benchmark if its configuration changed.')
        if status.get('error'):
            st.error(status['error'])
        show_results(st, path.parent, status)
        if status.get('storage_cleared_at'):
            st.success('This test’s Neo4j graph and Chroma data have been cleared. Saved reports are kept. Run starts a fresh test.')
        else:
            st.caption('Clear test data removes this test’s Neo4j graph and Chroma document index. Your reports, test files and normal chat documents stay saved.')
            pending_key = 'confirm-clear-' + status['job_id']
            if st.button('Clear test data', disabled=bool(active_job()), key='clear-' + status['job_id']):
                st.session_state[pending_key] = True
            if st.session_state.get(pending_key):
                st.warning('Clear the database data for this test? Pilot and full runs sharing its benchmark workspace are affected. A results archive is saved on the VM first.')
                if st.button('Confirm clear test data', disabled=bool(active_job()), key='confirm-' + status['job_id']):
                    try:
                        from app.benchmark_control import clear_test_data
                        clear_test_data(root, status['job_id'], owner_id=owner_id)
                        st.session_state.pop(pending_key, None)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        trace = path.parent / 'latest_trace.json'
        if trace.exists():
            st.download_button('Download latest parser/agent trace', trace.read_text(),
                file_name='benchmark-latest-trace.json', mime='application/json', key='bench-trace-' + status['job_id'])
    @st.fragment(run_every=2)
    def progress():
        try:
            render_progress()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning('Benchmark display failed (%s)', type(exc).__name__)
            st.error('Benchmark progress could not be read. Saved data was kept; retry after checking the services.')
    progress()
