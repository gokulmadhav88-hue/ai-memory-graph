"""Real cloud verification of extraction, graph/index persistence, and cited answers."""
from pathlib import Path
from time import perf_counter
import json
import os
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.runtime import create_runtime
from src.tracing import trace_run
from app.benchmark_jobs import write_json
from app.presentation import save_answer

folder = root / 'data' / 'presentations' / 'agent-verification'
folder.mkdir(parents=True, exist_ok=True)
source = folder / 'harbor_project.txt'
source.write_text('The Harbor project is managed by Leena. Leena works for Cedar Labs. '
    'Cedar Labs is based in Kozhikode. The Harbor project organizes archived manuals '
    'so its team can find information in these documents.', encoding='utf-8')
started = perf_counter()
with create_runtime(demo=False) as runtime:
    print(json.dumps({'stage': 'ingestion_started'}), flush=True)
    with trace_run('ingestion', metadata={'mode': 'configured_model', 'filename': source.name}) as trace:
        report = runtime.ingestion.ingest_document(source, replace=os.getenv('VERIFY_REUSE_DOCUMENT') != '1')
    if report['status'] != 'skipped_duplicate' or not (folder / 'ingestion.json').exists():
        write_json(folder / 'ingestion.json', {'report': report, 'trace': trace.export()})
    notes = {nid for nid, note in runtime.graph_store.notes.items() if note['doc_id'] == source.stem}
    edges = [dict(e, subject=runtime.graph_store.nodes[e['source_node_id']]['name'],
                     object=runtime.graph_store.nodes[e['target_node_id']]['name'])
             for e in runtime.graph_store.edges.values() if set(e.get('source_note_ids', [])) & notes]
    pairs = [(e['subject'].casefold(), e['relation_type'].casefold(), e['object'].casefold()) for e in edges]
    print(json.dumps({'stage': 'ingestion_finished', 'status': report['status'], 'facts': pairs,
                      'seconds': round(perf_counter() - started, 2)}), flush=True)
    if report['status'] == 'failed' or report.get('vector_pending') or report.get('index_errors'):
        raise ValueError('Document ingestion failed')
    expected = [('harbor', 'leena'), ('leena', 'cedar'), ('cedar', 'kozhikode')]
    if not all(any(s in a and o in b for a, _, b in pairs) for s, o in expected):
        raise ValueError('A directly stated relationship was missed; inspect ingestion.json')
    checks = []
    for index, (question, expected) in enumerate([
            ('Who manages the Harbor project?', 'leena'),
            ('Where is Cedar Labs based?', 'kozhikode'),
            ("Which organization employs the Harbor project's manager?", 'cedar'),
            ('What is the budget of the Harbor project?', None)]):
        print(json.dumps({'stage': 'question_started', 'question': question}), flush=True)
        with trace_run('question', metadata={'mode': 'configured_model', 'question': question}) as trace:
            response = runtime.query.answer_question(question, allow_external=False)
        write_json(folder / f'question-{index}.json', {'question': question, 'response': response, 'trace': trace.export()})
        okay = ((expected in response['answer_text'].casefold() and not response['insufficient_evidence'] and bool(response['sources']))
                if expected else response['insufficient_evidence'] and not response.get('processing_error'))
        check = {'question': question, 'answer': response['answer_text'], 'passed': bool(okay),
                 'seconds': response.get('timings_seconds', {}).get('total'),
                 'source_count': len(response['sources'])}
        checks.append(check)
        print(json.dumps(dict(check, stage='question_finished')), flush=True)
        if okay and expected:
            save_answer(root / 'data/presentations', question, response, trace.export())
        if not okay:
            write_json(folder / 'verification.json', {'passed': False, 'checks': checks, 'facts': pairs})
            raise ValueError('Real question check failed; inspect the saved trace')
    write_json(folder / 'verification.json', {'passed': True, 'checks': checks, 'facts': pairs,
               'model': 'qwen2.5:3b', 'demo': False, 'seconds': round(perf_counter()-started, 2)})
