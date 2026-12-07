"""Conservative, source-checked graph queries for a small explicit grammar.

An unsupported question, ambiguous edge, missing quote, qualification or changed
fact returns None so the normal model/reviewer workflow handles it. This module
contains no document names, answers, or fallback factual knowledge.
"""
from dataclasses import dataclass
import re

from .schemas import EvidenceKind


def _clean(text):
    return ' '.join(text.casefold().replace('’', "'").split()).strip(' .!?')


def _name(text):
    return re.sub(r'^the\s+', '', _clean(text))


def _request(question):
    text = _clean(question)
    patterns = [
        (r'who manages (.+)', (('managed_by',),)),
        (r'who is (?:the )?manager of (.+)', (('managed_by',),)),
        (r'where is (.+) based', (('based_in',),)),
        (r'where is (.+) located', (('located_in',),)),
        (r'(?:which|what) (?:organization|organisation|company) employs (?:the )?(.+)\x27s manager',
            (('managed_by',), ('works_for', 'employed_by'))),
        (r'(?:which|what) (?:organization|organisation|company) does (.+) work for',
            (('works_for', 'employed_by'),)),
        (r'who employs (.+)', (('works_for', 'employed_by'),)),
    ]
    for pattern, steps in patterns:
        match = re.fullmatch(pattern, text)
        if match:
            return _name(match.group(1)), steps
    return None


def _statements(fact):
    subject, obj = _clean(fact.subject), _clean(fact.object)
    relation = fact.relation.casefold()
    variants = {
        'managed_by': [f'{subject} is managed by {obj}', f'{obj} manages {subject}'],
        'works_for': [f'{subject} works for {obj}', f'{subject} is employed by {obj}', f'{obj} employs {subject}'],
        'employed_by': [f'{subject} is employed by {obj}', f'{subject} works for {obj}', f'{obj} employs {subject}'],
        'based_in': [f'{subject} is based in {obj}'],
        'located_in': [f'{subject} is located in {obj}'],
    }
    # Initial articles do not change a named entity. Require the entire sentence.
    return {_name(statement) for statement in variants.get(relation, [])}


@dataclass(frozen=True)
class GraphProof:
    answer: str
    facts: tuple

    @property
    def ids(self):
        return [fact.evidence_id for fact in self.facts]

    def compact_answer(self):
        result = {'answer_text': self.answer, 'answerable': True, 'evidence_ids': self.ids}
        if len(self.facts) > 1:
            result['inference_steps'] = [
                {'description': f'{f.subject} {f.relation.replace("_", " ")} {f.object}.',
                 'evidence_ids': [f.evidence_id]} for f in self.facts]
        return result


def graph_proof(question, evidence):
    request = _request(question)
    if request is None or evidence.omitted_ids:
        return None
    anchor, steps = request
    facts = evidence.of_kind(EvidenceKind.GRAPH_FACT)
    chunks = evidence.of_kind(EvidenceKind.CHUNK)
    if not facts or not chunks:
        return None
    # Temporal, negative and uncertain passages need semantic review.
    if any(re.search(r'\b(?:not|never|no longer|formerly|previously|later|earlier|before|after|'
                     r'since|until|during|might|may|could|perhaps|reportedly|allegedly|left|quit|'
                     r'resigned|ceased|replaced|disputed|instead)\b|\b\d{4}\b', chunk.text, re.I)
           for chunk in chunks):
        return None
    sentences = {chunk.note_id: [_name(s) for s in re.split(r'(?<=[.!?])\s+', chunk.text)]
                 for chunk in chunks}
    chain = []
    names = {anchor}
    for relations in steps:
        matches = [fact for fact in facts if fact.relation.casefold() in relations and _name(fact.subject) == anchor]
        targets = {_name(fact.object) for fact in matches}
        if len(targets) != 1:
            return None
        # Every competing edge at this step must have an exact source statement.
        for fact in matches:
            if not any(set(sentences.get(nid, ())) & _statements(fact) for nid in fact.source_note_ids):
                return None
        chain.append(matches[0])
        anchor = _name(matches[0].object)
        names.add(anchor)
    allowed = {relation for relations in steps for relation in relations}
    known = set().union(*[_statements(fact) for fact in facts if fact.relation.casefold() in allowed])
    cues = []
    if 'managed_by' in allowed:
        cues.append(r'manag\w*|leads?|runs?|directs?')
    if {'works_for', 'employed_by'} & allowed:
        cues.append(r'employ\w*|works?\s+(?:for|at)|hired|joined')
    if {'based_in', 'located_in'} & allowed:
        cues.append(r'based|located|headquarters?|offices?|moved')
    cue = re.compile(r'\b(?:' + '|'.join(cues) + r')\b', re.I)
    # A relevant but unrecognized assertion (including an unextracted competing
    # fact) prevents this shortcut. It is left to the normal semantic reviewer.
    for rows in sentences.values():
        for sentence in rows:
            if cue.search(sentence) and any(re.search(r'(?<!\w)' + re.escape(n) + r'(?!\w)', sentence) for n in names):
                if sentence not in known:
                    return None
    return GraphProof(chain[-1].object, tuple(chain))
