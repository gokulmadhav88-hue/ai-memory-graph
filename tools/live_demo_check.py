"""Verify a small real document and answer on EC2; preserve its actual evidence."""
from pathlib import Path
from time import perf_counter
import json
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.runtime import create_runtime
from src.tracing import trace_run
from app.benchmark_jobs import write_json
from app.presentation import save_answer

target = root / 'data' / 'presentations'
target.mkdir(parents=True, exist_ok=True)
start = perf_counter()
with create_runtime(demo=False) as runtime:
    if any(c.model != 'qwen2.5:3b' or c.provider != 'ollama' for c in runtime.clients.values()):
        raise ValueError('The requested real cloud model is not configured for all agents')
    print(json.dumps({'phase': 'reading_demo_document', 'model': 'qwen2.5:3b'}), flush=True)
    with trace_run('ingestion', metadata={'mode': 'configured_model', 'filename': 'demo_atlas.txt'}) as trace:
        report = runtime.ingestion.ingest_document(root / 'data' / 'raw_documents' / 'demo_atlas.txt')
    write_json(target / 'ingestion-trace.json', trace.export())
    write_json(target / 'ingestion-report.json', report)
    print(json.dumps({'phase': 'document_complete', 'status': report['status'],
                      'notes': len(runtime.graph_store.notes), 'entities': len(runtime.graph_store.nodes),
                      'relationships': len(runtime.graph_store.edges),
                      'elapsed_seconds': round(perf_counter()-start, 2)}), flush=True)
    if report['status'] == 'failed' or report.get('index_errors') or report.get('vector_pending'):
        raise ValueError('Demo document did not finish cleanly')
    question = 'Who manages Atlas?'
    print(json.dumps({'phase': 'answering', 'question': question}), flush=True)
    with trace_run('question', metadata={'mode': 'configured_model', 'question': question}) as trace:
        response = runtime.query.answer_question(question, allow_external=False)
    save_answer(target, question, response, trace.export())
    check = {'phase': 'verified' if 'maya' in response['answer_text'].lower() and response['sources'] and not response['insufficient_evidence'] else 'needs_review',
             'model': 'qwen2.5:3b', 'demo': False, 'answer': response['answer_text'],
             'question_seconds': response.get('timings_seconds', {}).get('total'),
             'total_seconds': round(perf_counter()-start, 2), 'source_count': len(response['sources']),
             'relationships': len(runtime.graph_store.edges)}
    write_json(target / 'verification.json', check)
    print(json.dumps(check), flush=True)
    if check['phase'] != 'verified':
        raise ValueError('The real answer needs review before demonstration')
