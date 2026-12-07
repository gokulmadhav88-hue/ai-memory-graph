"""Query -> retrieval -> reasoning -> critic -> cited response."""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter

from src.query.query_agent import plan_query, MAX_QUESTION_CHARS
from src.query.retrieval_agent import retrieve
from src.reasoning.reasoning_agent import write_answer, NO_INFO_TEXT, FAILED_TEXT
from src.reasoning.critic_agent import review_answer, MAX_RETRIES, answer_complete
from src.tracing import emit
from src.performance import query_scope, budget_exhausted


def processing_failed(draft, decision):
    return any(str(w).startswith('internal answer step failed:') for w in draft.warnings) or \
        'Critic audit failed (' in decision.get('reason', '')


def _reasoning_trace(draft):
    """Expose declared answer artifacts, never private model analysis."""
    fields = ('answer_text', 'claims', 'evidence_used', 'evidence_sufficient',
              'missing_info', 'missing_items', 'conflicts', 'state', 'warnings')
    return {name: getattr(draft, name) for name in fields if hasattr(draft, name)}


def _trace_result(output, *, output_type='validated_agent_output'):
    # A validated agent may fall back without calling its model.
    return {'output_type': output_type, 'model_call_not_guaranteed': True, 'output': output}


def _append_web_sources(draft, cited, sources, evidence_items):
    """Expose cited web evidence without putting it in the private knowledge stores."""
    for item in draft.web_evidence:
        if item.evidence_id not in cited:
            continue
        evidence_items.append(item.to_dict())
        sources['web:' + item.evidence_id] = {
            'doc_id': item.url, 'source_filename': item.url,
            'source_type': 'web', 'url': item.url,
            'retrieved_at': item.retrieved_at, 'evidence_ids': [item.evidence_id],
        }


def _usage_snapshot(clients):
    """Optional client counters; scripted clients need not implement usage()."""
    snapshots = {}
    for client in clients:
        if client is None or id(client) in snapshots:
            continue
        usage = getattr(client, 'usage', None)
        if callable(usage):
            try:
                value = usage()
            except Exception:
                continue  # diagnostics must not turn a working answer into a failure
            if isinstance(value, dict):
                snapshots[id(client)] = (client, dict(value))
    return snapshots


def _usage_delta(before):
    totals = {}
    for client, initial in before.values():
        try:
            final = client.usage()
        except Exception:
            continue
        if not isinstance(final, dict):
            continue
        for key in ('calls', 'input_tokens', 'output_tokens', 'elapsed_seconds'):
            start, end = initial.get(key), final.get(key)
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                totals[key] = totals.get(key, 0) + max(0, end - start)
    return totals


def _evidence_bundles(pool, top_k, retry_k_step, max_retries):
    """Expand a ranked, immutable retrieval snapshot without renumbering citations.

    Store retrieval already orders graph passages by proximity and vector passages
    by similarity. These are relevance signals, not measured error probabilities.
    Larger reserves are deliberately kept out of the first answer's model context.
    """
    bundles = []
    for attempt in range(max_retries + 1):
        limit = min(100, top_k + attempt * retry_k_step)
        bundle = {**pool, 'chunks': pool['chunks'][:limit]}
        bundle['was_filtered'] = pool.get('was_filtered', False) or len(pool['chunks']) > limit
        bundles.append(bundle)
    return bundles


class QueryPipeline:
    def __init__(self, graph_store, vector_store, *, query_llm=None, reasoning_llm=None,
                 critic_llm=None, top_k=5, graph_depth=2, min_score=0.25,
                 max_graph_facts=20, max_retries=MAX_RETRIES, retry_k_step=3,
                 allow_external=False, search=None):
        for name, value, lower, upper in (
            ('top_k', top_k, 1, 100), ('graph_depth', graph_depth, 1, 5),
            ('max_graph_facts', max_graph_facts, 1, 100),
            ('max_retries', max_retries, 0, MAX_RETRIES), ('retry_k_step', retry_k_step, 0, 100),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f'{name} must be an integer between {lower} and {upper}')
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) \
                or not math.isfinite(min_score) or not 0 <= min_score <= 1:
            raise ValueError('min_score must be a finite number between 0 and 1')
        self.graph_store = graph_store
        self.vector_store = vector_store
        self.query_llm = query_llm
        self.reasoning_llm = reasoning_llm
        self.critic_llm = critic_llm
        self.top_k = top_k
        self.graph_depth = graph_depth
        self.min_score = min_score
        self.max_graph_facts = max_graph_facts
        self.max_retries = max_retries
        self.retry_k_step = retry_k_step
        self.allow_external = allow_external
        self.search = search

    def _read_evidence_pool(self, plan):
        """One bounded store snapshot per question, including retry candidates."""
        pool_k = min(100, self.top_k + self.max_retries * self.retry_k_step)
        # Include the alternate source now, so a critic retry never needs a new
        # graph traversal or vector search merely to change the retrieval route.
        pool_plan = {**plan, 'route': 'hybrid'} if self.max_retries else plan
        with self.graph_store.lock:
            self.graph_store.refresh()
            evidence = retrieve(pool_plan, pool_k, graph_store=self.graph_store,
                                vector_store=self.vector_store, graph_depth=self.graph_depth,
                                min_score=self.min_score, max_graph_facts=self.max_graph_facts)
            source_notes = {}
            for item in evidence['chunks'] + evidence['graph_facts']:
                ids = [item['note_id']] if 'note_id' in item else item['source_note_ids']
                for nid in ids:
                    if nid not in source_notes:
                        source_notes[nid] = self.graph_store.get_note(nid)
            # Source data can change during ingestion; preserve exact provenance
            # from this read for every candidate, including unshown reserve items.
            return deepcopy(evidence), deepcopy(source_notes)

    def _review_with_reserves(self, question, draft, evidence, retries, pool, bundles, use_web):
        if bundles is not None or retries >= self.max_retries:
            return review_answer(question, draft, evidence, retries, llm=self.critic_llm,
                                 allow_external=use_web), bundles
        # Prepare only local data in the worker. The critic is the only LLM call;
        # no speculative graph access or extra model competes for scarce GPU RAM.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='evidence-reserve') as executor:
            pending = executor.submit(_evidence_bundles, pool, self.top_k,
                                      self.retry_k_step, self.max_retries)
            decision = review_answer(question, draft, evidence, retries, llm=self.critic_llm,
                                     allow_external=use_web)
            return decision, pending.result()

    @query_scope
    def answer_question(self, question, history=None, *, allow_external=None):
        use_web = self.allow_external if allow_external is None else bool(allow_external and self.allow_external)
        if not isinstance(question, str):
            raise TypeError('question must be a string')
        if not question.strip():
            raise ValueError('question is empty or has no searchable text')
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f'question must be at most {MAX_QUESTION_CHARS} characters')
        started = perf_counter()
        timings = dict.fromkeys(('planning', 'retrieval', 'reasoning', 'critic'), 0.0)
        usage = _usage_snapshot((self.query_llm, self.reasoning_llm, self.critic_llm))
        stage = perf_counter()
        emit('query', 'started', {'question': question}, attempt=0)
        plan = plan_query(question, history, llm=self.query_llm)
        timings['planning'] += perf_counter() - stage
        emit('query', 'completed', _trace_result(plan), attempt=0)
        retries = 0
        feedback = None
        evidence_pool = bundles = None
        while True:
            stage = perf_counter()
            emit('retrieval', 'started', {'plan': plan, 'cached': evidence_pool is not None}, attempt=retries)
            if evidence_pool is None:
                evidence_pool, source_notes = self._read_evidence_pool(plan)
                evidence = _evidence_bundles(evidence_pool, self.top_k, self.retry_k_step, 0)[0]
            else:
                evidence = bundles[retries]
            timings['retrieval'] += perf_counter() - stage
            emit('retrieval', 'completed', {**_trace_result(evidence, output_type='retrieved_store_evidence'),
                 'cached': retries > 0, 'candidate_chunks': len(evidence_pool['chunks'])},
                 attempt=retries)
            stage = perf_counter()
            emit('reasoning', 'started', {'evidence_ids': [item['evidence_id'] for item in
                 evidence['chunks'] + evidence['graph_facts']]}, attempt=retries)
            draft = write_answer(question, evidence, llm=self.reasoning_llm,
                                 normalized_question=plan['rewritten_query'], critic_feedback=feedback,
                                 allow_external=use_web, search=self.search)
            timings['reasoning'] += perf_counter() - stage
            emit('reasoning', 'completed', _trace_result(_reasoning_trace(draft)), attempt=retries)
            stage = perf_counter()
            emit('critic', 'started', {'draft_answer': draft.answer_text}, attempt=retries)
            decision, bundles = self._review_with_reserves(question, draft, evidence, retries,
                                                           evidence_pool, bundles, use_web)
            timings['critic'] += perf_counter() - stage
            emit('critic', 'completed', _trace_result(decision), attempt=retries)
            if decision['action'] == 'accept' or retries >= self.max_retries or budget_exhausted():
                break
            retries += 1
            feedback = decision['reason']
            emit('retry', 'started', {'critic_feedback': feedback}, attempt=retries)
            refined = decision['refined_query'] or plan['rewritten_query']
            key = ' '.join(refined.split()).casefold()
            existing = {' '.join(q.split()).casefold() for q in (question, plan['rewritten_query'])}
            if key not in existing:
                # Critic feedback guides the next answer over the reserve. A new
                # planner call cannot add evidence to the request-local snapshot.
                plan = {**plan, 'rewritten_query': refined}
            plan = {**plan, 'attempt': retries, 'route': 'hybrid'}
            emit('retry', 'completed', {'plan': plan, 'critic_feedback': feedback,
                 'evidence_source': 'prefetched_bundle'}, attempt=retries)
        emit('answer', 'started', {'supported': decision['supported']}, attempt=retries)
        valid = decision['supported']
        sources = {}
        cited = (draft.cited_ids() | set(re.findall(r'\[([A-Za-z]\d+)\]', draft.answer_text))) if valid else set()
        evidence_items = []
        for item in evidence['chunks'] + evidence['graph_facts']:
            if item['evidence_id'] not in cited:
                continue
            evidence_items.append(item)
            note_ids = [item['note_id']] if 'note_id' in item else item['source_note_ids']
            for nid in note_ids:
                note = source_notes.get(nid)
                if note is None:
                    continue
                source = sources.setdefault(nid, {k: note.get(k) for k in
                    ('doc_id', 'section', 'note_id', 'source_filename', 'page')})
                ids = source.setdefault('evidence_ids', [])
                if item['evidence_id'] not in ids:
                    ids.append(item['evidence_id'])
        _append_web_sources(draft, cited, sources, evidence_items)
        warnings = list(draft.warnings)
        if not valid:
            warnings.append(decision['reason'])
        if evidence.get('notes'):
            warnings.append(evidence['notes'])
        timings['total'] = perf_counter() - started
        generation_error = processing_failed(draft, decision)
        result = {'answer_text': draft.answer_text if valid else FAILED_TEXT if generation_error else NO_INFO_TEXT,
                'processing_error': generation_error,
                'sources': list(sources.values()), 'confidence': draft.confidence if valid else 0.0,
                'retries_used': retries, 'insufficient_evidence': not (valid and answer_complete(draft)),
                'state': draft.state.value if draft.state and valid else 'INSUFFICIENT',
                'external_used': bool(valid and draft.external_used),
                'warnings': list(dict.fromkeys(warnings)), 'evidence': evidence_items,
                'retrieval_stats': {'store_reads': 1, 'cache_hits': retries,
                                    'candidate_chunks': len(evidence_pool['chunks']),
                                    'prepared_bundles': len(bundles or [evidence])},
                'timings_seconds': {k: round(v, 6) for k, v in timings.items()},
                'llm_usage': _usage_delta(usage)}
        emit('answer', 'completed', _trace_result(result, output_type='final_cited_response'), attempt=retries)
        return result


def answer_question(question, history=None, *, pipeline=None):
    if pipeline is None:
        from src.runtime import create_runtime
        with create_runtime() as runtime:
            return runtime.query.answer_question(question, history)
    return pipeline.answer_question(question, history)
