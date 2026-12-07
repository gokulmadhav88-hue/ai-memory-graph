"""One real AWS ingestion and two-hop answer in a disposable isolated workspace."""
from pathlib import Path
import json
import sys
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.runtime import create_runtime
from src.tracing import trace_run
from app.benchmark_jobs import write_json

scope = 'prototype_check_20261030'
folder = root / 'data' / 'presentations' / scope
folder.mkdir(parents=True, exist_ok=True)
source = folder / 'prototype_source.txt'
source.write_text('Saffron is managed by Isha. Isha works for Delta Research.', encoding='utf-8')
with create_runtime(demo=False, graph_id=scope, collection_name=scope) as runtime:
    with trace_run('ingestion', metadata={'mode': 'real_cloud', 'workspace': scope}) as trace:
        report = runtime.ingestion.ingest_document(source, replace=True)
    write_json(folder / 'ingestion.json', {'report': report, 'trace': trace.export()})
    print(json.dumps({'phase': 'ingestion', 'report': report}), flush=True)
    assert report['status'] != 'failed' and not report.get('vector_pending') and not report.get('index_errors')
    question = "Which organization employs Saffron's manager?"
    started = perf_counter()
    with trace_run('question', metadata={'mode': 'real_cloud', 'workspace': scope}) as trace:
        response = runtime.query.answer_question(question, allow_external=False)
    result = {'question': question, 'response': response, 'trace': trace.export(),
              'seconds': round(perf_counter() - started, 2), 'workspace': scope}
    write_json(folder / 'answer.json', result)
    okay = ('delta research' in response['answer_text'].casefold() and response['sources']
            and not response.get('processing_error') and not response['insufficient_evidence'])
    print(json.dumps({'phase': 'verified' if okay else 'failed', 'answer': response['answer_text'],
        'seconds': result['seconds'], 'model_calls': response.get('llm_usage', {}).get('calls'),
        'sources': len(response['sources'])}), flush=True)
    assert okay, 'Real two-hop answer verification failed; inspect the saved trace'
