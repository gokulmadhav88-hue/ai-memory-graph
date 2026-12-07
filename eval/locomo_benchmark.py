"""Prepare a read-only baseline comparison; run model phases on the cloud only.

No base-paper module is imported: its utils.py initializes/downloads models.
References are evaluation data and are never passed to answer_question.
"""
from pathlib import Path
from collections import Counter
from statistics import mean, median
from time import perf_counter, sleep
import argparse
import hashlib
import json
import os
import re
import math


def installed_model_digests(clients):
    """Record the local Ollama artifacts, not just mutable model tag names."""
    from urllib.request import urlopen
    selected = next(iter(clients.values()))
    if any(c.provider != 'ollama' for c in clients.values()):
        raise ValueError('This comparison expects the cloud-hosted Ollama models')
    with urlopen(selected.ollama_base_url + '/api/tags', timeout=10) as response:
        raw = response.read(1048577)
    if len(raw) > 1048576:
        raise ValueError('Unexpected model inventory size')
    inventory = {r['name']: r.get('digest') for r in json.loads(raw).get('models', [])}
    digests = {c.model: inventory.get(c.model) for c in clients.values()}
    if not all(digests.values()):
        raise ValueError('Expected model artifact is not installed on the VM')
    return digests


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_pair(prediction, reference, lexical=False):
    # Reproduce the local baseline's set-token F1 and case-insensitive exact match.
    p, r = str(prediction).strip(), str(reference).strip()
    def tokens(text):
        return set(text.lower().replace('.', ' ').replace(',', ' ').replace('!', ' ').replace('?', ' ').split())
    pt, rt = tokens(p), tokens(r)
    common = len(pt & rt)
    scores = {'f1': 2 * common / (len(pt) + len(rt)) if p and r and pt and rt else 0.0,
              'exact_match': int(bool(p and r) and p.lower() == r.lower())}
    if lexical:
        from nltk import word_tokenize
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from rouge_score.rouge_scorer import RougeScorer
        # Fail clearly if tokenization resources are absent; never silently score 0.
        pred, ref = word_tokenize(p.lower()), word_tokenize(r.lower())
        for order in range(1, 5):
            scores[f'bleu{order}'] = sentence_bleu([ref], pred,
                weights=tuple(1 / order if index < order else 0 for index in range(4)),
                smoothing_function=SmoothingFunction().method1) if p and r else 0.0
        rouge = RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True).score(r, p) if p and r else {}
        scores.update({name + '_f': rouge[name].fmeasure if rouge else 0.0
                       for name in ('rouge1', 'rouge2', 'rougeL')})
    return scores


def metric_comparison(rows):
    """Preserve baseline field names and distinguish unavailable from zero.

    All values stay on their native scales, including negative cosine similarity.
    An average is only reported when every selected question has the metric.
    """
    keys = sorted(set().union(*(set(row.get('metrics', {})) | set(row.get('baseline_metrics', {}))
                                for row in rows))) if rows else []
    result = []
    for key in keys:
        values = {}
        for label, field in (('current', 'metrics'), ('baseline', 'baseline_metrics')):
            numeric = [row.get(field, {}).get(key) for row in rows]
            numeric = [value for value in numeric if type(value) in (int, float) and math.isfinite(value)]
            values[label + '_count'] = len(numeric)
            values[label] = mean(numeric) if len(numeric) == len(rows) else None
        status = 'available' if values['current'] is not None and values['baseline'] is not None else (
            'not computed' if values['current_count'] == 0 else 'incomplete')
        result.append({'metric': key, **values, 'count': len(rows), 'status': status})
    return result


def prepare(dataset_path, baseline_path, output):
    dataset_path, baseline_path, output = map(Path, (dataset_path, baseline_path, output))
    data = json.loads(dataset_path.read_text(encoding='utf-8'))
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty output directory; existing evaluation artifacts are preserved')
    output.mkdir(parents=True, exist_ok=True)
    docs = output / 'documents'
    docs.mkdir()
    cases, seen_categories, sample_ids = [], Counter(), set()
    for index, row in enumerate(baseline['individual_results']):
        sid, category = int(row['sample_id']), int(row['category'])
        original = next((q for q in data[sid]['qa'] if q['question'] == row['question']
                         and int(q['category']) == category), None)
        if original is None:
            raise ValueError('Saved question not found in the referenced dataset sample')
        reference = original.get('adversarial_answer') if category == 5 else original.get('answer')
        if str(reference) != str(row['reference']):
            raise ValueError('Baseline reference differs from dataset; investigate before comparing')
        seen_categories[category] += 1
        sample_ids.add(sid)
        recomputed = score_pair(row['prediction'], row['reference'])
        if abs(recomputed['f1'] - row['metrics']['f1']) > 1e-8:
            raise ValueError('Baseline F1 does not match the inspected scoring implementation')
        cases.append({'case_id': f'{index:04d}', 'sample_id': sid, 'category': category,
                      'question': row['question'], 'reference': row['reference'],
                      'baseline_prediction': row['prediction'], 'baseline_metrics': row['metrics'],
                      'split': 'pilot' if seen_categories[category] <= 2 else 'heldout'})
    for sid in sorted(sample_ids):
        conversation = data[sid]['conversation']
        for key, turns in conversation.items():
            if not re.fullmatch(r'session_\d+', key) or not isinstance(turns, list):
                continue
            date = conversation.get(key + '_date_time', '')
            # Only original conversational text and timestamps; no QA, summaries,
            # reference answers, or baseline predictions enter ingestion documents.
            text = '\n\n'.join(f"Conversation date: {date}. Speaker: {turn['speaker']}. "
                               f"Dialogue ID: {turn.get('dia_id', '')}. {turn['text']}" for turn in turns)
            (docs / f'locomo_{sid}_{key}.txt').write_text(text, encoding='utf-8')
    (output / 'cases.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in cases), encoding='utf-8')
    manifest = {'baseline_model': baseline['model'], 'baseline_sha256': sha(baseline_path),
                'dataset_sha256': sha(dataset_path), 'cases_sha256': sha(output / 'cases.jsonl'),
                'sample_ids': sorted(sample_ids), 'questions': len(cases),
                'categories': dict(seen_categories), 'pilot_questions': sum(c['split'] == 'pilot' for c in cases),
                'baseline_metrics': baseline['aggregate_metrics']['overall'],
                'namespace_prefix': 'amg_bench_' + sha(dataset_path)[:8],
                'document_sha256': {p.name: sha(p) for p in sorted(docs.glob('*.txt'))},
                'limitations': ['Subset reproduction; not the full published-paper benchmark.',
                    'Legacy category-5 references use adversarial_answer; report abstention separately.',
                    'Legacy category-5 prompts offered two answer choices in randomized order.',
                    'New pipeline uses citation-checked generative answers; prompt protocol differs.',
                    'Dialogue sessions are documents, not an exact reproduction of A-Mem note construction.',
                    'Web search must remain disabled for this comparison.']}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return {'questions': len(cases), 'documents': len(manifest['document_sha256']),
            'pilot_questions': manifest['pilot_questions'], 'samples': sorted(sample_ids)}


def run_cases(cases, pipeline, checkpoint, identity, lexical=False, on_progress=None, stop_requested=None):
    checkpoint = Path(checkpoint)
    try:
        saved = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else {'identity': identity, 'results': []}
    except (OSError, ValueError):
        raise ValueError('Checkpoint is unreadable. Preserve it and start a fresh run.') from None
    if not isinstance(saved, dict) or saved.get('identity') != identity:
        raise ValueError('Checkpoint configuration changed. Use a new checkpoint for a new model/code/profile.')
    if not isinstance(saved.get('results'), list):
        raise ValueError('Checkpoint results are malformed. Preserve it and start a fresh run.')
    expected = {case['case_id']: case for case in cases}
    recorded = set()
    for row in saved['results']:
        if (not isinstance(row, dict) or row.get('case_id') not in expected or row['case_id'] in recorded
                or not isinstance(row.get('metrics'), dict)
                or row.get('reference') != expected[row['case_id']]['reference']
                or row.get('question') != expected[row['case_id']]['question']):
            raise ValueError('Checkpoint results do not match the selected questions. Start a fresh run.')
        recorded.add(row['case_id'])
    done = {r['case_id'] for r in saved['results']}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if stop_requested is not None and stop_requested():
            break
        if case['case_id'] in done:
            continue
        start = perf_counter()
        response, failure = None, None
        try:
            response = pipeline.answer_question(case['question'], allow_external=False)
            if not isinstance(response, dict) or not isinstance(response.get('answer_text'), str):
                raise ValueError('Malformed answer response')
            if response.get('processing_error'):
                failure = 'ModelProcessingError'
        except Exception as exc:
            failure = type(exc).__name__
            response = None
        raw = response['answer_text'] if response else ''
        prediction = re.sub(r'\[(?:E|F|W)\d+\]', '', raw).strip()
        scores = score_pair(prediction, case['reference'], lexical)
        saved['results'].append({'case_id': case['case_id'], 'sample_id': case['sample_id'],
            'category': case['category'], 'question': case['question'], 'reference': case['reference'],
            'prediction': raw, 'scored_prediction': prediction, 'metrics': scores,
            'baseline_metrics': case['baseline_metrics'], 'error': failure,
            'insufficient_evidence': response.get('insufficient_evidence') if response else None,
            'sources': response.get('sources', []) if response else [],
            'evidence': response.get('evidence', []) if response else [],
            'latency_seconds': perf_counter() - start,
            'timings_seconds': response.get('timings_seconds', {}) if response else {},
            'llm_usage': response.get('llm_usage', {}) if response else {}})
        temporary = checkpoint.with_suffix(checkpoint.suffix + '.tmp')
        temporary.write_text(json.dumps(saved, indent=2), encoding='utf-8')
        for attempt in range(10):
            try:
                temporary.replace(checkpoint)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.02)
        done.add(case['case_id'])
        if on_progress is not None:
            on_progress(saved, case)
        if on_progress is None:
            print(json.dumps({'completed': case['case_id'], 'error': failure}), flush=True)
    return saved


def summarize(saved):
    rows = saved['results']
    factual = [r for r in rows if r['category'] != 5]
    adversarial = [r for r in rows if r['category'] == 5]
    metric_keys = sorted(set.intersection(*(set(r['metrics']) & set(r['baseline_metrics']) for r in rows))) if rows else []
    groups = {}
    for label, group in [('legacy_all', rows), ('non_adversarial', factual)] + [
            (f'category_{k}', [r for r in rows if r['category'] == k]) for k in range(1, 6)]:
        groups[label] = {'count': len(group), 'new_percent': {
            k: 100 * mean(r['metrics'][k] for r in group) for k in metric_keys} if group else {},
            'baseline_percent': {k: 100 * mean(r['baseline_metrics'][k] for r in group)
                                 for k in metric_keys} if group else {}}
    return {'completed': len(rows), 'errors': sum(r['error'] is not None for r in rows),
            'groups': groups, 'median_latency_seconds': median(r['latency_seconds'] for r in rows) if rows else None,
            'metric_comparison': metric_comparison(rows),
            'non_adversarial_metric_comparison': metric_comparison(factual),
            'adversarial_abstention_rate': mean(r['insufficient_evidence'] is True for r in adversarial) if adversarial else None,
            'note': 'Legacy all-question overlap is not a corrected adversarial accuracy metric. '
                    'Citations alone are removed for scoring; answer words are not rewritten. '
                    'Do not claim published-paper improvement from this subset or a pilot.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--dataset', required=True)
    prep.add_argument('--baseline', required=True)
    prep.add_argument('--output', required=True)
    for name in ('ingest', 'ask'):
        cmd = commands.add_parser(name)
        cmd.add_argument('bundle')
        cmd.add_argument('--expected-model', default='qwen2.5:3b')
        if name == 'ask':
            cmd.add_argument('--split', choices=('pilot', 'heldout', 'all'), default='pilot')
            cmd.add_argument('--checkpoint', required=True)
            cmd.add_argument('--lexical', action='store_true')
    report = commands.add_parser('report')
    report.add_argument('checkpoint')
    args = p.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.dataset, args.baseline, args.output), indent=2))
        return
    if args.command == 'report':
        print(json.dumps(summarize(json.loads(Path(args.checkpoint).read_text())), indent=2))
        return
    bundle = Path(args.bundle)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if sha(bundle / 'cases.jsonl') != manifest['cases_sha256']:
        raise ValueError('Cases changed after preparation')
    for name, digest in manifest['document_sha256'].items():
        if sha(bundle / 'documents' / name) != digest:
            raise ValueError('Conversation document changed after preparation')
    cases = [json.loads(line) for line in (bundle / 'cases.jsonl').read_text().splitlines()]
    if args.command == 'ask':
        cases = [c for c in cases if args.split == 'all' or c['split'] == args.split]
        if len({c['sample_id'] for c in cases}) != 1:
            raise ValueError('This checkpoint runner requires one sample; prepare separate sample runs')
    if len(manifest['sample_ids']) != 1:
        raise ValueError('Use separate bundles/workspaces for multiple conversation samples')
    namespace = f"{manifest['namespace_prefix']}_{manifest['sample_ids'][0]}"
    os.environ.update(NEO4J_GRAPH_ID=namespace, CHROMA_COLLECTION=namespace, ALLOW_WEB_SEARCH='0')
    from src.runtime import create_runtime
    with create_runtime() as runtime:
        models = {name: client.model for name, client in runtime.clients.items()}
        if any(model != args.expected_model for model in models.values()):
            raise ValueError('Agent model overrides differ from --expected-model; fix them before benchmarking')
        if args.command == 'ingest':
            for document in sorted((bundle / 'documents').glob('*.txt')):
                result = runtime.ingestion.ingest_document(document)
                print(json.dumps({'file': document.name, 'result': result}), flush=True)
                if result['status'] == 'failed' or result.get('index_errors') or result.get('vector_pending'):
                    raise RuntimeError('Ingestion incomplete. Fix it before asking benchmark questions.')
        else:
            required = {Path(name).stem for name in manifest['document_sha256']}
            if (not required <= set(runtime.graph_store.documents) or
                    any(runtime.graph_store.documents[name].get('status') != 'complete' for name in required)):
                raise ValueError('Ingest the complete conversation successfully first')
            if (runtime.ingestion.graph_agent.flush_vector_outbox() or
                    any(note.get('vector_pending') for note in runtime.graph_store.notes.values()) or
                    any(doc.get('vector_delete_note_ids') for doc in runtime.graph_store.documents.values())):
                raise ValueError('Resolve pending vector indexing/cleanup before benchmarking')
            source = Path(__file__).resolve().parents[1] / 'src'
            fingerprint = hashlib.sha256(b''.join(x.relative_to(source).as_posix().encode() + b'\0' +
                hashlib.sha256(x.read_bytes()).digest() for x in sorted(source.rglob('*.py')))).hexdigest()
            identity = {'models': models, 'model_digests': installed_model_digests(runtime.clients),
                        'cases_sha256': manifest['cases_sha256'], 'source_sha256': fingerprint,
                        'profile': os.getenv('QUERY_PROFILE', 'full'), 'split': args.split,
                        'query_timeout': os.getenv('QUERY_TIMEOUT_SECONDS', '0'),
                        'retries': runtime.query.max_retries, 'lexical': args.lexical, 'web_enabled': False,
                        'ollama_context': os.getenv('OLLAMA_NUM_CTX', '8192'), 'namespace': namespace,
                        'extraction_schema': os.getenv('OLLAMA_EXTRACTION_SCHEMA', '0'),
                        'retrieval': {'top_k': runtime.query.top_k, 'depth': runtime.query.graph_depth,
                                      'min_score': runtime.query.min_score, 'max_facts': runtime.query.max_graph_facts}}
            print(json.dumps(summarize(run_cases(cases, runtime.query, args.checkpoint, identity, args.lexical)), indent=2))


if __name__ == '__main__':
    main()
