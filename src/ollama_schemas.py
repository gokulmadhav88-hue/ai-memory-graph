"""Constrain CPU model output shapes; semantic validation remains in each agent."""


def _object(properties, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties) if required is None else required,
            'additionalProperties': False}


def _array(item):
    return {'type': 'array', 'items': item}


def output_schema(agent, prompt=''):
    text = {'type': 'string'}
    ids = _array(text)
    if agent == 'query':
        return _object({'rewritten_query': text, 'route': {'type': 'string', 'enum': ['graph', 'vector', 'hybrid']},
                        'target_entities': ids})
    if agent == 'critic':
        return _object({'supported': {'type': 'boolean'}, 'reason': {'type': 'string', 'maxLength': 240}})
    if agent == 'graph':
        import json
        try:
            data, _ = json.JSONDecoder().raw_decode(prompt.lstrip())
        except (ValueError, TypeError):
            return None
        if isinstance(data, dict) and 'candidates' in data:
            return _object({'node_id': {'type': ['string', 'null']}})
        return _object({'action': {'type': 'string', 'enum': ['add', 'merge', 'update', 'retain', 'retire']},
                        'target_ids': ids, 'reason': {'type': 'string', 'maxLength': 240}})
    if agent != 'reasoning':
        return None
    if prompt.startswith('[TASK:ANSWER]'):
        return _object({'answer_text': text, 'evidence_ids': ids, 'answerable': {'type': 'boolean'},
            'missing_information': {'type': ['string', 'null']},
            'inference_steps': _array(_object({'description': text, 'evidence_ids': ids})),
            'conflicts': _array(_object({'description': text, 'side_a_ids': ids, 'side_b_ids': ids})),
            'temporal_checks': _array(_object({'statement': text, 'earlier_id': text, 'later_id': text}))},
            ['answer_text', 'evidence_ids', 'answerable'])
    properties = {
        'answer_text': text,
        'claims': _array(_object({'claim_id': text, 'text': text,
            'source': {'type': 'string', 'enum': ['GRAPH', 'WEB', 'GRAPH_WEB_CONFLICT']},
            'kind': {'type': 'string', 'enum': ['explicit', 'derived']},
            'evidence_ids': ids, 'sub_question': text},
            ['claim_id', 'text', 'source', 'evidence_ids'])),
        'missing_items': _array(_object({'sub_question': text, 'description': text})),
        'conflicts': _array(_object({'kind': {'type': 'string', 'enum': ['internal', 'graph_web']},
            'description': text, 'side_a_ids': ids, 'side_b_ids': ids})),
        'reasoning_steps': _array(_object({'step': {'type': 'integer'}, 'description': text, 'evidence_ids': ids})),
        'temporal_checks': _array(_object({'statement': text, 'earlier_id': text, 'later_id': text})),
        'sub_questions': _array(_object({'text': text, 'status': {'type': 'string', 'enum': ['answered', 'partial', 'missing']}})),
        'triage': _array(_object({'evidence_id': text, 'relevance': {'type': 'string',
            'enum': ['relevant', 'irrelevant', 'contradicting', 'duplicate']}, 'reason': text})),
        'assumptions': ids, 'verify_topics': ids,
        'verification': _array(_object({'topic': text, 'status': {'type': 'string',
            'enum': ['agree', 'conflict', 'unverifiable', 'inconclusive']}, 'explanation': text})),
    }
    return _object(properties, ['answer_text', 'claims'])
