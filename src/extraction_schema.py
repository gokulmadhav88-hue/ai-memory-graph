"""Optional Ollama grammar for extraction shape; evidence validation still runs."""
def extraction_schema():
    entity = {'type': 'object', 'properties': {
        'name': {'type': 'string'}, 'type': {'type': 'string', 'enum': [
            'Person', 'Organization', 'Product', 'Location', 'Event', 'Concept', 'Date', 'Other']}},
        'required': ['name', 'type'], 'additionalProperties': False}
    relation = {'type': 'object', 'properties': {
        key: {'type': 'string'} for key in ('subject', 'relation', 'object', 'evidence_quote')}}
    relation['properties']['event_time'] = {'type': ['string', 'null']}
    relation.update(required=list(relation['properties']), additionalProperties=False)
    return {'type': 'object', 'properties': {
        'is_informative': {'type': 'boolean'},
        'entities': {'type': 'array', 'items': entity},
        'relations': {'type': 'array', 'items': relation},
        'keywords': {'type': 'array', 'items': {'type': 'string'}},
        'tags': {'type': 'array', 'items': {'type': 'string'}},
        'context': {'type': 'string'}, 'title': {'type': 'string'}},
        'required': ['is_informative', 'entities', 'relations', 'keywords', 'tags', 'context', 'title'],
        'additionalProperties': False}
