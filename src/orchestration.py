"""Optional LangGraph orchestration; existing agent and storage contracts stay intact.

Ingestion is one transactional node because splitting its commit/outbox protocol
across independent graph nodes would weaken replacement guarantees. Query stages
are separate nodes with a conditional critic edge and at most two retries.
"""
from __future__ import annotations

import re
from time import perf_counter
from typing import Any, TypedDict

from src.pipeline import QueryPipeline, _usage_snapshot, _usage_delta, _reasoning_trace, _trace_result, _append_web_sources, processing_failed, _evidence_bundles
from src.query.query_agent import plan_query, MAX_QUESTION_CHARS
from src.reasoning.reasoning_agent import write_answer, NO_INFO_TEXT, FAILED_TEXT
from src.reasoning.critic_agent import answer_complete
from src.tracing import emit
from src.performance import query_scope, budget_exhausted


class QuestionState(TypedDict, total=False):
    allow_external: bool
    question: str
    history: Any
    plan: dict
    evidence: dict
    evidence_pool: dict
    evidence_bundles: Any
    source_notes: dict
    draft: Any
    decision: dict
    retries: int
    feedback: Any
    started: float
    timings: dict
    usage: dict
    result: dict


def _graph_api():
    try:
        from langgraph.graph import StateGraph, START, END
    except ImportError as exc:
        raise RuntimeError("Install requirements-langgraph.txt before selecting PIPELINE_ENGINE=langgraph") from exc
    return StateGraph, START, END


class LangGraphQueryPipeline(QueryPipeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        StateGraph, START, END = _graph_api()
        graph = StateGraph(QuestionState)
        for name, callback in (("plan", self._plan), ("retrieve", self._retrieve),
                               ("reason", self._reason), ("critic", self._critic),
                               ("retry", self._retry), ("finalize", self._finalize)):
            graph.add_node(name, callback)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "reason")
        graph.add_edge("reason", "critic")
        graph.add_conditional_edges("critic", self._route,
                                    {"retry": "retry", "finalize": "finalize"})
        graph.add_edge("retry", "retrieve")
        graph.add_edge("finalize", END)
        self.graph = graph.compile()

    @query_scope
    def answer_question(self, question, history=None, *, allow_external=None):
        use_web = self.allow_external if allow_external is None else bool(allow_external and self.allow_external)
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        if not question.strip():
            raise ValueError("question is empty or has no searchable text")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
        state = self.graph.invoke({"question": question, "history": history, 'allow_external': use_web,
                                  "retries": 0, "feedback": None, "started": perf_counter(),
                                  "timings": dict.fromkeys(("planning", "retrieval", "reasoning", "critic"), 0.0),
                                  "usage": _usage_snapshot((self.query_llm, self.reasoning_llm, self.critic_llm))},
                                 {"recursion_limit": 32})
        return state["result"]

    def _plan(self, state):
        started = perf_counter()
        emit('query', 'started', {'question': state['question']}, attempt=state['retries'])
        plan = plan_query(state["question"], state["history"], llm=self.query_llm)
        timings = dict(state["timings"])
        timings["planning"] += perf_counter() - started
        emit('query', 'completed', _trace_result(plan), attempt=state['retries'])
        return {"plan": plan, "timings": timings}

    def _retrieve(self, state):
        started = perf_counter()
        cached = 'evidence_pool' in state
        emit('retrieval', 'started', {'plan': state['plan'], 'cached': cached}, attempt=state['retries'])
        if cached:
            pool, source_notes = state['evidence_pool'], state['source_notes']
            evidence = state['evidence_bundles'][state['retries']]
        else:
            pool, source_notes = self._read_evidence_pool(state['plan'])
            evidence = _evidence_bundles(pool, self.top_k, self.retry_k_step, 0)[0]
        timings = dict(state["timings"])
        timings["retrieval"] += perf_counter() - started
        emit('retrieval', 'completed', {**_trace_result(evidence, output_type='retrieved_store_evidence'),
             'cached': cached, 'candidate_chunks': len(pool['chunks'])},
             attempt=state['retries'])
        return {"evidence": evidence, 'evidence_pool': pool,
                "source_notes": source_notes, "timings": timings}

    def _reason(self, state):
        started = perf_counter()
        emit('reasoning', 'started', {'evidence_ids': [item['evidence_id'] for item in
             state['evidence']['chunks'] + state['evidence']['graph_facts']]}, attempt=state['retries'])
        draft = write_answer(state["question"], state["evidence"], llm=self.reasoning_llm,
                             normalized_question=state["plan"]["rewritten_query"],
                             critic_feedback=state["feedback"],
                             allow_external=state['allow_external'], search=self.search)
        timings = dict(state["timings"])
        timings["reasoning"] += perf_counter() - started
        emit('reasoning', 'completed', _trace_result(_reasoning_trace(draft)), attempt=state['retries'])
        return {"draft": draft, "timings": timings}

    def _critic(self, state):
        started = perf_counter()
        emit('critic', 'started', {'draft_answer': state['draft'].answer_text}, attempt=state['retries'])
        decision, bundles = self._review_with_reserves(state['question'], state['draft'],
            state['evidence'], state['retries'], state['evidence_pool'],
            state.get('evidence_bundles'), state['allow_external'])
        timings = dict(state["timings"])
        timings["critic"] += perf_counter() - started
        emit('critic', 'completed', _trace_result(decision), attempt=state['retries'])
        return {"decision": decision, "timings": timings, 'evidence_bundles': bundles}

    def _route(self, state):
        return "finalize" if (state["decision"]["action"] == "accept" or
                               state["retries"] >= self.max_retries or budget_exhausted()) else "retry"

    def _retry(self, state):
        retries = state["retries"] + 1
        decision, plan = state["decision"], state["plan"]
        emit('retry', 'started', {'critic_feedback': decision['reason']}, attempt=retries)
        refined = decision["refined_query"] or plan["rewritten_query"]
        key = " ".join(refined.split()).casefold()
        existing = {" ".join(q.split()).casefold() for q in (state["question"], plan["rewritten_query"])}
        timings = dict(state["timings"])
        if key not in existing:
            plan = {**plan, 'rewritten_query': refined}
        next_plan = {**plan, 'attempt': retries, 'route': 'hybrid'}
        emit('retry', 'completed', {'plan': next_plan, 'critic_feedback': decision['reason'],
             'evidence_source': 'prefetched_bundle'}, attempt=retries)
        return {"retries": retries, "feedback": decision["reason"],
                "plan": next_plan, "timings": timings}

    def _finalize(self, state):
        draft, evidence, decision = state["draft"], state["evidence"], state["decision"]
        emit('answer', 'started', {'supported': decision['supported']}, attempt=state['retries'])
        valid = decision["supported"]
        cited = (draft.cited_ids() | set(re.findall(r"\[([A-Za-z]\d+)\]", draft.answer_text))) if valid else set()
        sources, evidence_items = {}, []
        for item in evidence["chunks"] + evidence["graph_facts"]:
            if item["evidence_id"] not in cited:
                continue
            evidence_items.append(item)
            ids = [item["note_id"]] if "note_id" in item else item["source_note_ids"]
            for nid in ids:
                note = state["source_notes"].get(nid)
                if note is None:
                    continue
                source = sources.setdefault(nid, {k: note.get(k) for k in
                                                   ("doc_id", "section", "note_id", "source_filename", "page")})
                citations = source.setdefault("evidence_ids", [])
                if item["evidence_id"] not in citations:
                    citations.append(item["evidence_id"])
        _append_web_sources(draft, cited, sources, evidence_items)
        warnings = list(draft.warnings)
        if not valid:
            warnings.append(decision["reason"])
        if evidence.get("notes"):
            warnings.append(evidence["notes"])
        timings = dict(state["timings"], total=perf_counter() - state["started"])
        generation_error = processing_failed(draft, decision)
        result = {"answer_text": draft.answer_text if valid else FAILED_TEXT if generation_error else NO_INFO_TEXT,
                           'processing_error': generation_error,
                           "sources": list(sources.values()), "confidence": draft.confidence if valid else 0.0,
                           "retries_used": state["retries"],
                           "insufficient_evidence": not (valid and answer_complete(draft)),
                           "state": draft.state.value if draft.state and valid else "INSUFFICIENT",
                           "external_used": bool(valid and draft.external_used),
                           "warnings": list(dict.fromkeys(warnings)), "evidence": evidence_items,
                           'retrieval_stats': {'store_reads': 1, 'cache_hits': state['retries'],
                               'candidate_chunks': len(state['evidence_pool']['chunks']),
                               'prepared_bundles': len(state.get('evidence_bundles') or [evidence])},
                           "timings_seconds": {k: round(v, 6) for k, v in timings.items()},
                           "llm_usage": _usage_delta(state["usage"])}
        emit('answer', 'completed', _trace_result(result, output_type='final_cited_response'),
             attempt=state['retries'])
        return {'result': result}


class IngestionState(TypedDict, total=False):
    file_path: str
    replace: bool
    report: dict


class LangGraphIngestionPipeline:
    """Expose the existing atomic ingestion operation through a compiled graph."""
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.graph_agent = pipeline.graph_agent
        self.extractor = pipeline.extractor
        StateGraph, START, END = _graph_api()
        builder = StateGraph(IngestionState)
        builder.add_node("transactional_ingestion", lambda state: {
            "report": pipeline.ingest_document(state["file_path"], state["replace"])})
        builder.add_edge(START, "transactional_ingestion")
        builder.add_edge("transactional_ingestion", END)
        self.graph = builder.compile()

    def ingest_document(self, file_path, replace=False):
        return self.graph.invoke({"file_path": str(file_path), "replace": replace})["report"]
