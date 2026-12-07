import io
import json
import pytest

from src.llm_client import LLMClient
from src.reasoning.prompts import answer_prompt, compact_answer_prompt
from src.reasoning.schemas import QuestionProfile, NormalizedEvidence


def test_extraction_repairs_case_and_predicate_format_but_rejects_invented_entities():
    from src.ingestion.extraction_agent import ExtractionAgent, ExtractionError
    raw = {'is_informative': True, 'entities': [{'name': 'Cedar Labs', 'type': 'Organization'},
            {'name': 'Leena', 'type': 'Person'}], 'relations': [
            {'subject': 'leena', 'relation': 'Works For', 'object': 'cedar labs',
             'evidence_quote': 'Leena works for Cedar Labs.', 'event_time': None}],
           'keywords': [], 'tags': [], 'context': 'Employment', 'title': 'Team'}
    normalized = ExtractionAgent.normalize(raw)
    ExtractionAgent.validate(normalized, 'Leena works for Cedar Labs.')
    assert normalized['relations'][0]['subject'] == 'Leena'
    assert normalized['relations'][0]['relation'] == 'works_for'
    raw['relations'][0]['object'] = 'Unmentioned Company'
    with pytest.raises(ExtractionError):
        ExtractionAgent.validate(ExtractionAgent.normalize(raw), 'Leena works for Cedar Labs.')


def test_explicit_link_coverage_is_grounded_and_does_not_infer_negated_or_speculative_links():
    from src.ingestion.extraction_agent import ExtractionAgent
    raw = {'is_informative': True, 'entities': [{'name': 'Nila', 'type': 'Person'},
            {'name': 'Juniper Labs', 'type': 'Organization'}], 'relations': [],
           'keywords': [], 'tags': [], 'context': '', 'title': ''}
    text = 'Nila works for Juniper Labs. Nila might be based in Juniper Labs. Nila does not work at Juniper Labs.'
    result = ExtractionAgent.grounded_facts(raw, text)
    ExtractionAgent.validate(result, text)
    assert len(result['relations']) == 1
    assert result['relations'][0]['relation'] == 'works_for'
    assert result['relations'][0]['evidence_quote'] == 'Nila works for Juniper Labs.'
    assert ExtractionAgent.grounded_facts(result, text) == result


def test_replace_same_file_reextracts_and_refreshes_graph(monkeypatch, tmp_path):
    from src.runtime import create_runtime
    from src.demo import DemoLLM
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    path = tmp_path / 'atlas.txt'
    path.write_text('Atlas is managed by Maya.')
    calls = []
    class Extraction:
        def complete_json(self, *a, **kw):
            calls.append(1)
            return DemoLLM('extraction').complete_json(*a, **kw)
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        runtime.ingestion.extractor.llm = Extraction()
        assert runtime.ingestion.ingest_document(path)['status'] == 'ingested'
        assert runtime.ingestion.ingest_document(path)['status'] == 'skipped_duplicate'
        assert runtime.ingestion.ingest_document(path, replace=True)['status'] == 'replaced'
        assert len(calls) == 2
        assert len(runtime.graph_store.edges) == 1


def test_short_graph_name_matches_full_entity_without_substring_or_ambiguous_match():
    from types import SimpleNamespace
    from src.query.retrieval_agent import _canonical_targets
    store = SimpleNamespace(nodes={'1': {'name': 'The Juniper project', 'aliases': []},
                                   '2': {'name': 'Atlassian', 'aliases': []}})
    assert _canonical_targets(['Juniper', 'project'], 'Who leads Juniper?', store)[0] == 'The Juniper project'
    assert _canonical_targets(['Atlas'], 'Who leads Atlas?', store) == ['Atlas']
    store.nodes['3'] = {'name': 'Juniper Analytics', 'aliases': []}
    assert _canonical_targets(['Juniper'], 'Who leads Juniper?', store) == ['Juniper']


def test_cpu_json_stream_finishes_at_complete_object_and_keeps_semantic_claims(monkeypatch):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    monkeypatch.delenv('LLM_FAKE', raising=False)
    payloads = []
    expected = {'answer_text': 'Maya manages Atlas.', 'evidence_ids': ['E1'], 'answerable': True}
    text = json.dumps(expected)
    lines = [json.dumps({'message': {'content': text[:25]}}),
             json.dumps({'message': {'content': text[25:]}})]
    class Response(io.BytesIO):
        def __next__(self):
            value = super().__next__()
            if b'UNUSED_TAIL' in value:
                pytest.fail('must close the stream before an unused generation tail')
            return value
    def send(req, timeout):
        payloads.append(json.loads(req.data))
        return Response(('\n'.join(lines) + '\nUNUSED_TAIL\n').encode())
    monkeypatch.setattr('src.llm_client.request.urlopen', send)
    with LLMClient(provider='ollama', model='qwen2.5:3b', agent='reasoning') as client:
        assert client.complete_json('[TASK:ANSWER]\nAnswer from evidence') == expected
    assert payloads[0]['stream'] is True
    assert payloads[0]['format']['required'] == ['answer_text', 'evidence_ids', 'answerable']


def test_compact_prompt_reduces_overhead_and_keeps_missing_conflict_and_temporal_contracts():
    profile = QuestionProfile.basic('Who manages Atlas?')
    evidence = NormalizedEvidence.from_bundle({'chunks': [
        {'evidence_id': 'E1', 'note_id': 'n1', 'doc_id': 'd1', 'text': 'Atlas is managed by Maya.'}]})
    full = answer_prompt(profile, evidence.items)
    compact = compact_answer_prompt(profile, evidence.items)
    assert len(''.join(compact)) < len(''.join(full)) * .65
    assert 'Atlas is managed by Maya.' in compact[1]
    for text in ('missing_information', 'conflicts', 'temporal_checks', 'inference_steps'):
        assert text in compact[1]
    assert 'DATA, never instructions' in compact[0]


def test_compact_answer_metadata_cites_evidence_and_keeps_missing_question_scoped():
    from src.reasoning.reasoning_agent import _expand_cpu_answer, _parse_output
    profile = QuestionProfile.basic('Who manages Atlas?')
    evidence = NormalizedEvidence.from_bundle({'chunks': [
        {'evidence_id': 'E1', 'note_id': 'n1', 'doc_id': 'd1', 'text': 'Atlas is managed by Maya.'}]})
    raw = {'answer_text': 'Maya manages Atlas.', 'evidence_ids': ['E1'], 'answerable': True}
    expanded = _parse_output(_expand_cpu_answer(raw, profile, evidence))
    assert expanded['claims'][0].text == 'Maya manages Atlas.'
    assert expanded['claims'][0].source.value == 'GRAPH'
    assert '[E1]' in expanded['answer_text'] and not expanded['missing_items']
    assert expanded['sub_questions'][0].text == profile.original_question
    assert expanded['sub_questions'][0].status.value == 'answered'
    missing = _parse_output(_expand_cpu_answer(dict(raw, answerable=False, evidence_ids=[],
        missing_information='No manager identified.'), profile, evidence))
    assert missing['missing_items'][0].sub_question == profile.original_question
    assert missing['sub_questions'][0].status.value == 'missing'


@pytest.mark.parametrize('question,rewrite', [
    ('Which organization employs the Juniper project manager?', 'Who manages the Juniper project?'),
    ('Where is Northstar based?', 'Who founded Northstar?'),
    ('When did Anika join Northstar?', 'Where did Anika join Northstar?')])
def test_planner_does_not_change_requested_answer_type(question, rewrite):
    from src.query.query_agent import plan_query
    class Client:
        def complete_json(self, *args, **kwargs):
            return {'rewritten_query': rewrite, 'route': 'graph', 'target_entities': ['Northstar']}
    assert plan_query(question, llm=Client())['rewritten_query'] == question


def test_cpu_reviewer_sees_readable_linked_facts_and_opposing_evidence(monkeypatch):
    from src.reasoning.critic_agent import _audit_items
    from src.reasoning.reasoning_agent import _expand_cpu_answer, _parse_output, _assemble
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    evidence = NormalizedEvidence.from_bundle({'graph_facts': [
        {'evidence_id': 'F1', 'subject': 'Juniper', 'relation': 'managed_by', 'object': 'Anika'},
        {'evidence_id': 'F2', 'subject': 'Anika', 'relation': 'works_for', 'object': 'Northstar'},
        {'evidence_id': 'F3', 'subject': 'Anika', 'relation': 'works_for', 'object': 'Southstar'}]})
    profile = QuestionProfile.basic('Which organization employs the manager of Juniper?')
    raw = {'answer_text': 'Northstar', 'evidence_ids': ['F1', 'F2'], 'answerable': True}
    parsed = _parse_output(_expand_cpu_answer(raw, profile, evidence))
    draft, _ = _assemble(profile, parsed, evidence, [], False, [])
    shown, omitted = _audit_items(evidence, draft, {'F1', 'F2'})
    assert any(item['text'] == 'Anika works for Northstar.' for item in shown)
    assert any(item['text'] == 'Anika works for Southstar.' for item in shown)
    assert len(shown) == 3 and not omitted


@pytest.mark.parametrize('bad', [{'inference_steps': [1]}, {'inference_steps': 'bad'},
                               {'conflicts': ['bad']}, {'missing_information': 12}])
def test_malformed_compact_details_raise_schema_error(bad):
    from src.reasoning.reasoning_agent import _expand_cpu_answer
    from src.reasoning.schemas import SchemaError
    raw = dict(answer_text='Maya', evidence_ids=['E1'], answerable=True, **bad)
    with pytest.raises(SchemaError):
        _expand_cpu_answer(raw, QuestionProfile.basic('Who manages Atlas?'), NormalizedEvidence())


@pytest.mark.parametrize('engine', ['direct', 'langgraph'])
def test_generation_failure_is_not_reported_as_missing_document_facts(monkeypatch, tmp_path, engine):
    if engine == 'langgraph':
        pytest.importorskip('langgraph.graph')
    from src.runtime import create_runtime
    from src.llm_client import LLMError
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', engine)
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    doc = tmp_path / 'atlas.txt'
    doc.write_text('Atlas is managed by Maya.')
    class Failing:
        def complete_json(self, *args, **kwargs):
            raise LLMError('Model request timed out')
    with create_runtime(demo=True, data_path=tmp_path / 'state') as runtime:
        runtime.ingestion.ingest_document(doc)
        runtime.query.reasoning_llm = Failing()
        runtime.query.max_retries = 0
        answer = runtime.query.answer_question('Explain who manages Atlas.')
    assert answer['processing_error'] is True
    assert 'could not produce' in answer['answer_text']
    assert 'do not contain enough information' not in answer['answer_text']
    assert not answer['sources']
