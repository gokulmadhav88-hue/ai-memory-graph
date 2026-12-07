"""Standalone, escaped HTML reports; no scripts or external resources required."""
from html import escape
import hashlib
from statistics import mean, pstdev
import json

from eval.locomo_benchmark import summarize

CATEGORIES = {1: 'Multi-hop', 2: 'Temporal', 3: 'Open-domain', 4: 'Single-hop', 5: 'Adversarial'}
METRICS = {'f1': 'F1', 'exact_match': 'Exact match',
           **{f'bleu{n}': f'BLEU-{n}' for n in range(1, 5)},
           'rouge1_f': 'ROUGE-1', 'rouge2_f': 'ROUGE-2', 'rougeL_f': 'ROUGE-L',
           'bert_precision': 'BERT precision', 'bert_recall': 'BERT recall', 'bert_f1': 'BERT F1',
           'meteor': 'METEOR', 'sbert_similarity': 'SBERT similarity'}


def question_trace_name(case_id):
    return hashlib.sha256(str(case_id).encode()).hexdigest()[:24] + '.json'


def evidence_dot(evidence, *, entities=()):
    facts = [e for e in evidence if all(e.get(k) for k in ('subject', 'relation', 'object'))]
    names = list(dict.fromkeys(str(name) for name in entities))
    lines = ['digraph evidence { graph [rankdir=TB]; node [shape=box, style=rounded];']
    lines.extend(json.dumps(name) + ';' for name in names)
    for fact in facts:
        lines.append(f'{json.dumps(str(fact["subject"]))} -> {json.dumps(str(fact["object"]))} '
                     f'[label={json.dumps(str(fact["relation"]))}];')
    return '\n'.join(lines + ['}']) if facts or names else None


def report_html(saved, status):
    summary = summarize(saved)
    rows = saved['results']
    esc = lambda value: escape(str(value), quote=True)
    demo = status.get('demo', saved['identity'].get('demo', False))
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
        '<title>AI Memory Graph — evaluation report</title><style>',
        'body{font:16px system-ui;max-width:1200px;margin:36px auto;padding:0 24px;color:#172033}',
        'h1{font-size:34px}h2{margin-top:32px}.cards{display:flex;gap:16px;flex-wrap:wrap}',
        '.card{border:1px solid #ddd;border-radius:10px;padding:20px;min-width:140px}',
        '.value{font-size:30px;font-weight:650}.notice{padding:16px;background:#fff3c4}',
        'table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border:1px solid #ddd;text-align:left;vertical-align:top}',
        'th{background:#eef3fa}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:12px}',
        '.bar{height:16px;background:#2563eb;margin:4px 0}.baseline{background:#94a3b8}',
        '@media print{details{break-inside:avoid}body{margin:0}.notice{border:1px solid #aaa}}',
        '</style><h1>AI Memory Graph — Results &amp; Evidence</h1>',
        f'<p>Run: {esc(status.get("run_label", status.get("job_id", "evaluation")))} · State: {esc(status.get("state", "partial"))}</p>']
    if demo:
        parts.append('<p class="notice">SCRIPTED PREVIEW — no real LLM. These scores and timings are not research results.</p>')
    else:
        parts.append('<p class="notice">Saved A-Mem subset comparison, not the full published-paper benchmark. '
                     'Primary comparison excludes adversarial references because the saved baseline has a scoring issue. '
                     'Partial/pilot scores do not establish full-run improvement. Errors remain in the denominator.</p>')
    primary = summary['groups']['non_adversarial']
    parts.append('<div class="cards">')
    for title, value in [('Evaluated questions', len(rows)), ('Errors', summary['errors']),
                         ('Passages read', status.get('documents_done', '—'))]:
        parts.append(f'<div class="card">{title}<div class="value">{esc(value)}</div></div>')
    if not demo:
        for key in ('f1', 'bleu1', 'rougeL_f'):
            if key in primary['new_percent']:
                parts.append(f'<div class="card">{METRICS[key]} (non-adversarial)<div class="value">{primary["new_percent"][key]:.2f}%</div></div>')
    parts.append('</div>')
    if not demo and rows:
        parts.append('<h2>All saved baseline metric fields — same non-adversarial questions</h2>'
                     '<p>Values use their original scales. Unavailable metrics are not replaced with zero.</p>'
                     '<table><tr><th>Metric</th><th>This run</th><th>Saved baseline</th><th>Availability</th></tr>')
        for item in summary['non_adversarial_metric_comparison']:
            display = lambda value: f'{value:.6f}' if value is not None else 'Not computed'
            parts.append('<tr><td>' + esc(METRICS.get(item['metric'], item['metric'])) + '</td><td>'
                         + display(item['current']) + '</td><td>' + display(item['baseline'])
                         + '</td><td>' + esc(item['status']) + '</td></tr>')
        parts.append('</table>')
        parts.append('<h2>Benchmark scores by category (%)</h2><table><tr><th>Category</th><th>Questions</th>')
        keys = list(primary['new_percent'])
        parts.extend(f'<th>{METRICS.get(k, esc(k))}</th>' for k in keys)
        parts.append('</tr>')
        for category, label in CATEGORIES.items():
            group = summary['groups'][f'category_{category}']
            parts.append(f'<tr><td>{label}{" (legacy overlap only)" if category == 5 else ""}</td><td>{group["count"]}</td>')
            parts.extend(f'<td>{group["new_percent"].get(k, 0):.2f}</td>' for k in keys)
            parts.append('</tr>')
        parts.append('</table><h2>Comparison on the same non-adversarial questions</h2><p>Blue: this run. Grey: saved local A-Mem reproduction.</p>')
        for key in keys:
            ours, baseline = primary['new_percent'][key], primary['baseline_percent'][key]
            parts.append(f'<p>{METRICS.get(key, esc(key))}: {ours:.2f}% / {baseline:.2f}%</p>'
                         f'<div class="bar" style="width:{max(0,min(100,ours)):.2f}%"></div>'
                         f'<div class="bar baseline" style="width:{max(0,min(100,baseline)):.2f}%"></div>')
        parts.append('<h2>Metric details — non-adversarial questions</h2><table><tr><th>Metric</th><th>Mean (%)</th><th>Standard deviation (%)</th></tr>')
        factual = [r for r in rows if r['category'] != 5]
        for key in keys:
            values = [r['metrics'][key] * 100 for r in factual]
            if values:
                parts.append(f'<tr><td>{METRICS.get(key, esc(key))}</td><td>{mean(values):.3f}</td><td>{pstdev(values):.3f}</td></tr>')
        parts.append('</table>')
        rate = summary['adversarial_abstention_rate']
        parts.append(f'<p>Median question time: {summary["median_latency_seconds"]:.2f} seconds.</p>')
        if rate is not None:
            parts.append(f'<p>Adversarial abstention: {rate:.1%}.</p>')
    parts.append('<h2>Questions, answers and evidence</h2>')
    for row in rows:
        parts.append(f'<details><summary>{esc(row["case_id"])} — {esc(row["question"])}</summary>'
                     f'<p><b>Answer:</b> {esc(row["prediction"])}</p><p><b>Reference:</b> {esc(row["reference"])}</p>'
                     f'<p>Category: {esc(CATEGORIES.get(row["category"], row["category"]))} · '
                     f'Time: {row["latency_seconds"]:.2f}s · Error: {esc(row.get("error") or "none")}</p>')
        facts = [e for e in row.get('evidence', []) if all(e.get(k) for k in ('subject', 'relation', 'object'))]
        if facts:
            parts.append('<table><tr><th>Subject</th><th>Relation</th><th>Object</th></tr>')
            parts.extend('<tr>' + ''.join(f'<td>{esc(e[k])}</td>' for k in ('subject', 'relation', 'object')) + '</tr>' for e in facts)
            parts.append('</table>')
        parts.append('<pre>' + esc(json.dumps({'sources': row.get('sources', []), 'evidence': row.get('evidence', [])}, indent=2)) + '</pre></details>')
    parts.append('<h2>Recorded run configuration</h2><pre>' + esc(json.dumps(saved['identity'], indent=2)) + '</pre></html>')
    return '\n'.join(parts)
