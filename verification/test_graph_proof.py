import pytest

from src.reasoning.graph_proof import graph_proof
from src.reasoning.schemas import NormalizedEvidence
from src.reasoning.reasoning_agent import write_answer, ReasoningConfig
from src.reasoning.critic_agent import review_answer


def bundle():
    return {'chunks': [{'evidence_id': 'E1', 'note_id': 'n1', 'doc_id': 'd1',
        'text': 'Juniper is managed by Anika. Anika works for Northstar. Northstar is based in Kyoto.'}],
        'graph_facts': [
            {'evidence_id': 'F1', 'subject': 'Juniper', 'relation': 'managed_by', 'object': 'Anika', 'source_note_ids': ['n1']},
            {'evidence_id': 'F2', 'subject': 'Anika', 'relation': 'works_for', 'object': 'Northstar', 'source_note_ids': ['n1']},
            {'evidence_id': 'F3', 'subject': 'Northstar', 'relation': 'based_in', 'object': 'Kyoto', 'source_note_ids': ['n1']}]}


@pytest.mark.parametrize('question,answer,ids', [
    ('Who manages Juniper?', 'Anika', ['F1']),
    ('Where is Northstar based?', 'Kyoto', ['F3']),
    ("Which organization employs Juniper's manager?", 'Northstar', ['F1', 'F2']),
    ('Which company does Anika work for?', 'Northstar', ['F2'])])
def test_source_checked_graph_answers_need_no_generation_or_model_review(monkeypatch, question, answer, ids):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    class NoModel:
        def complete_json(self, *args, **kwargs):
            pytest.fail('An exact source-checked path needs no generative call')
    evidence = bundle()
    draft = write_answer(question, evidence, llm=NoModel(), config=ReasoningConfig(compact_output=True, analyze_question=False))
    assert draft.answer_text.startswith(answer + ' [')
    assert draft.evidence_used == ids and draft.evidence_sufficient
    assert review_answer(question, draft, evidence, 0, llm=NoModel())['verification_method'] == 'source_checked_graph_path'


@pytest.mark.parametrize('change', ['competing_graph_fact', 'unextracted_conflict', 'negative', 'historical', 'wrong_quote', 'wrong_note'])
def test_ambiguous_qualified_or_unproven_links_require_normal_semantic_review(change):
    data = bundle()
    if change == 'competing_graph_fact':
        data['graph_facts'].append(dict(data['graph_facts'][1], evidence_id='F4', object='Southstar'))
        data['chunks'][0]['text'] += ' Anika works for Southstar.'
    elif change == 'unextracted_conflict':
        data['chunks'][0]['text'] += ' Anika also works for Southstar.'
    elif change == 'negative':
        data['chunks'][0]['text'] += ' Anika no longer works for Northstar.'
    elif change == 'historical':
        data['chunks'][0]['text'] = data['chunks'][0]['text'].replace('Anika works', 'In 2020, Anika works')
    elif change == 'wrong_quote':
        data['graph_facts'][1]['object'] = 'Southstar'
    elif change == 'wrong_note':
        data['graph_facts'][1]['source_note_ids'] = ['other-note']
    assert graph_proof("Which organization employs Juniper's manager?", NormalizedEvidence.from_bundle(data)) is None


@pytest.mark.parametrize('question', ['Who manages JuniperX?', 'What is the budget of Juniper?',
                                     'Who manages Juniper and when did they start?', 'Explain the research.'])
def test_other_questions_are_not_guessed_from_graph(question):
    assert graph_proof(question, NormalizedEvidence.from_bundle(bundle())) is None


def test_graph_proof_never_approves_a_different_answer_with_valid_citations(monkeypatch):
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    question = "Which organization employs Juniper's manager?"
    draft = write_answer(question, bundle(), llm=None, config=ReasoningConfig(compact_output=True, analyze_question=False))
    draft.answer_text = 'Anika [F1] [F2]'
    draft.claims[0].text = 'Anika'
    class Reject:
        def complete_json(self, *args, **kwargs):
            return {'supported': False, 'reason': 'This names the manager instead of the employer.'}
    assert review_answer(question, draft, bundle(), 0, llm=Reject())['supported'] is False
