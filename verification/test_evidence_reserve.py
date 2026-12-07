"""Retries expand a per-question snapshot without another store/model planner read."""
import html
import re
from threading import Event, RLock

import pytest

from src.demo import DemoLLM
from src.pipeline import QueryPipeline, _evidence_bundles
from src.reasoning.schemas import AnswerDraft
from src.tracing import trace_run


class Graph:
    def __init__(self):
        self.lock = RLock()
        self.refreshes = self.traversals = 0
        self.notes = {f'n{i}': {'note_id': f'n{i}', 'doc_id': 'atlas',
            'source_filename': 'original.txt', 'content': f'Atlas report {i}.'} for i in range(1, 7)}

    def refresh(self):
        self.refreshes += 1

    def query_subgraph(self, entity_names, depth):
        self.traversals += 1
        return {'nodes': [], 'edges': []}

    def get_note(self, note_id):
        return self.notes.get(note_id)

    def is_note_active(self, note_id):
        return note_id in self.notes


class Vectors:
    def __init__(self, graph):
        self.graph, self.calls = graph, []

    def query(self, text, top_k):
        self.calls.append((text, top_k))
        return [{'note_id': key, 'text': note['content'], 'score': 1 - i * .05,
                 'metadata': {'doc_id': 'atlas'}} for i, (key, note) in enumerate(self.graph.notes.items())][:top_k]


class Planner(DemoLLM):
    def __init__(self):
        super().__init__('query')
        self.calls = 0

    def complete_json(self, *args, **kwargs):
        self.calls += 1
        return super().complete_json(*args, **kwargs)


class Writer(DemoLLM):
    def __init__(self):
        super().__init__('reasoning')
        self.bundle_sizes = []

    def complete_json(self, prompt, **kwargs):
        if prompt.startswith('[TASK:ANALYSIS]'):
            return super().complete_json(prompt, **kwargs)
        items = re.findall(r'<evidence id="([^"]+)"[^>]*>(.*?)</evidence>', prompt, re.S)
        self.bundle_sizes.append(len(items))
        eid, text = items[-1]
        text = html.unescape(text).strip()
        return {'answer_text': f'{text} [{eid}]', 'claims': [
            {'claim_id': 'C1', 'text': text, 'source': 'GRAPH', 'kind': 'explicit', 'evidence_ids': [eid]}]}


class Critic:
    def __init__(self, graph):
        self.graph, self.calls = graph, 0

    def complete_json(self, prompt, **kwargs):
        self.calls += 1
        # Simulate concurrent document changes after the read. Provenance of the
        # final answer must still describe the retrieved snapshot.
        for note in self.graph.notes.values():
            note['source_filename'] = 'changed-after-retrieval.txt'
        return {'supported': self.calls >= 3, 'reason': 'Try the evidence reserve.'}


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
def test_retries_expand_cached_evidence_and_preserve_citations(monkeypatch, engine):
    monkeypatch.setenv('QUERY_PROFILE', 'full')
    cls = QueryPipeline
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
        from src.orchestration import LangGraphQueryPipeline
        cls = LangGraphQueryPipeline
    graph = Graph()
    vector, planner, writer = Vectors(graph), Planner(), Writer()
    pipeline = cls(graph, vector, query_llm=planner, reasoning_llm=writer,
                   critic_llm=Critic(graph), top_k=1, retry_k_step=2, max_retries=2)
    with trace_run('question') as trace:
        result = pipeline.answer_question('What is the Atlas report?')
    assert not result['insufficient_evidence'] and result['retries_used'] == 2
    assert graph.refreshes == graph.traversals == len(vector.calls) == planner.calls == 1
    assert writer.bundle_sizes == [1, 3, 5]
    assert result['evidence'][0]['evidence_id'] == 'E5'
    assert result['sources'][0]['note_id'] == 'n5'
    assert result['sources'][0]['source_filename'] == 'original.txt'
    assert result['retrieval_stats'] == {'store_reads': 1, 'cache_hits': 2,
                                        'candidate_chunks': 5, 'prepared_bundles': 3}
    reads = [event['payload']['cached'] for event in trace.events
             if event['stage'] == 'retrieval' and event['status'] == 'completed']
    assert reads == [False, True, True]
    # A second question must read current stores, rather than using stale data.
    pipeline.answer_question('What is the Atlas report?')
    assert graph.refreshes == graph.traversals == len(vector.calls) == 2


def test_reserve_preparation_overlaps_critic_without_extra_store_access(monkeypatch):
    started, critic_done = Event(), Event()

    def prepare(*args):
        started.set()
        assert critic_done.wait(2), 'The critic must run while reserves are being prepared'
        return _evidence_bundles(*args)

    def review(*args, **kwargs):
        assert started.wait(2)
        critic_done.set()
        return {'action': 'accept', 'supported': True}

    monkeypatch.setattr('src.pipeline._evidence_bundles', prepare)
    monkeypatch.setattr('src.pipeline.review_answer', review)
    graph = Graph()
    pipeline = QueryPipeline(graph, Vectors(graph))
    evidence = {'chunks': [], 'graph_facts': []}
    decision, bundles = pipeline._review_with_reserves('question', AnswerDraft('draft'), evidence,
                                                      0, evidence, None, False)
    assert decision['supported'] and len(bundles) == 3
    assert graph.refreshes == graph.traversals == 0


def test_evidence_pool_size_is_bounded(monkeypatch):
    graph = Graph()
    sizes = []
    def read(plan, top_k, **kwargs):
        sizes.append(top_k)
        return {'chunks': [], 'graph_facts': []}
    monkeypatch.setattr('src.pipeline.retrieve', read)
    pipeline = QueryPipeline(graph, Vectors(graph), top_k=100, retry_k_step=100)
    pipeline._read_evidence_pool({'route': 'graph'})
    assert sizes == [100]
