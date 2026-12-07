"""Graph counts, workspace scoping and browser data escaping."""
from contextlib import nullcontext

from app.graph_view import graph_data, graph_html
from app.pipeline_view import show_trace
from src.ingestion.graph_agent import MemoryStore


def example_graph():
    graph = MemoryStore()
    graph.nodes = {
        'a': {'name': 'Atlas', 'entity_type': 'Product'},
        'b': {'name': 'Maya', 'entity_type': 'Person'},
    }
    graph.edges = {'e': {'source_node_id': 'a', 'target_node_id': 'b', 'relation_type': 'managed_by'}}
    graph.memories = {'m': {'content': 'Atlas is managed by Maya.', 'status': 'active'}}
    graph.notes = {'n': {'memory_id': 'm', 'source_filename': 'atlas.txt'}}
    graph.events = [{'action': 'add'}]
    graph.documents = {'atlas': {'status': 'complete'}}
    return graph


def test_two_entities_and_one_fact_can_have_six_neo4j_storage_nodes():
    graph = example_graph()
    entities = graph_data(graph)
    assert entities['total_nodes'] == 2 and entities['total_edges'] == 1
    storage = graph_data(graph, include_internal=True)
    assert storage['total_nodes'] == 6 and storage['total_edges'] == 2
    assert storage['counts'] == {'AMGEntity': 2, 'AMGMemory': 1, 'AMGNote': 1, 'AMGAudit': 1, 'AMGState': 1}
    assert {e['kind'] for e in storage['edges']} == {'AMG_FACT', 'AMG_SUPPORTS'}


def test_truncated_graph_keeps_real_totals_and_no_dangling_relationships():
    data = graph_data(example_graph(), include_internal=True, max_nodes=1)
    assert data['truncated'] and data['total_nodes'] == 6
    assert len(data['nodes']) == 1 and data['edges'] == []


def test_graph_html_does_not_allow_record_text_to_escape_script_context():
    graph = example_graph()
    graph.nodes['a']['name'] = '</script><script>alert("x")</script>&'
    html = graph_html(graph_data(graph))
    assert '</script><script>alert' not in html
    assert '\\u003c/script\\u003e' in html
    assert 'textContent=e.label' in html and 'textContent=JSON.stringify' in html
    assert 'https://' not in html and 'http://' in html  # SVG namespace, no CDN


def test_neo4j_inspector_uses_parameterized_workspace_scope_for_every_query():
    class Database:
        graph_id = 'workspace-private-a'
        def query(self, cypher, parameters):
            assert parameters['graph_id'] == self.graph_id
            if 'MATCH (n)' in cypher:
                assert 'n.graph_id=$graph_id' in cypher and 'n:AMGEntity' in cypher
            if 'MATCH (a)' in cypher:
                assert 'a.graph_id=$graph_id AND b.graph_id=$graph_id' in cypher
                assert 'a:AMGEntity AND b:AMGEntity' in cypher
            if 'count(n)' in cypher:
                return [{'labels': ['AMGEntity'], 'count': 2}]
            if 'count(r)' in cypher:
                return [{'count': 1}]
            if 'elementId(n)' in cypher:
                return [{'element_id': 'a', 'labels': ['AMGEntity'], 'props': {'name': 'Atlas'}},
                        {'element_id': 'b', 'labels': ['AMGEntity'], 'props': {'name': 'Maya'}}]
            assert parameters['node_ids'] == ['a', 'b']
            return [{'element_id': 'r', 'source': 'a', 'target': 'b', 'kind': 'AMG_FACT',
                     'props': {'relation_type': 'managed_by'}}]
    data = graph_data(Database())
    assert data['backend'] == 'Neo4j'
    assert data['total_nodes'] == 2 and data['total_edges'] == 1
    assert data['edges'][0]['label'] == 'managed_by'


def test_module_picker_only_renders_selected_stage_outputs():
    class UI:
        def __init__(self):
            self.outputs = []
        def subheader(self, *args): pass
        def caption(self, *args): pass
        def selectbox(self, label, options, **kwargs):
            assert label == 'Module' and options == ['parser', 'extraction']
            return 'extraction'
        def expander(self, *args, **kwargs): return nullcontext()
        def json(self, payload): self.outputs.append(payload)
    st = UI()
    show_trace(st, {'events': [{'stage': 'parser', 'status': 'completed', 'payload': {'text': 'private parser'}},
                              {'stage': 'extraction', 'status': 'completed', 'payload': {'entities': ['Atlas']}}]},
               include_download=False)
    assert st.outputs == [{'entities': ['Atlas']}]


def test_running_trace_does_not_expand_private_outputs_automatically():
    class UI:
        def subheader(self, *args): pass
        def caption(self, *args): pass
        def json(self, payload): raise AssertionError('Outputs require module selection')
    show_trace(UI(), {'events': [{'stage': 'parser', 'status': 'completed', 'payload': 'document text'}]}, live=True)


def test_completed_trace_waits_for_a_module_selection():
    class UI:
        def subheader(self, *args): pass
        def caption(self, *args): pass
        def selectbox(self, label, options, **kwargs):
            assert kwargs['index'] is None
            return None
        def json(self, payload): raise AssertionError('No module selected')
    show_trace(UI(), {'events': [{'stage': 'parser', 'status': 'completed', 'payload': 'document text'}]},
               include_download=False)
