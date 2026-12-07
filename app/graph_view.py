"""A self-contained, read-only graph inspector; no document data goes to a CDN."""
from __future__ import annotations

from collections import Counter
import json


MAX_NODES = 300
MAX_EDGES = 1200


def _local_projection(graph, include_internal):
    """Mirror the Neo4j adapter's projection for an offline/local workspace."""
    with graph.lock:
        snapshot = graph.snapshot()
    nodes = [{'id': str(nid), 'label': node.get('name', str(nid)),
              'kind': 'AMGEntity', 'properties': node}
             for nid, node in snapshot['nodes'].items()]
    edges = [{'id': str(eid), 'source': str(edge['source_node_id']),
              'target': str(edge['target_node_id']), 'label': edge['relation_type'],
              'kind': 'AMG_FACT', 'properties': edge}
             for eid, edge in snapshot['edges'].items()]
    if include_internal:
        for key, kind, label_field in [('memories', 'AMGMemory', 'content'),
                                       ('notes', 'AMGNote', 'source_filename')]:
            for nid, item in snapshot[key].items():
                nodes.append({'id': f'{kind}:{nid}', 'label': str(item.get(label_field) or kind)[:70],
                              'kind': kind, 'properties': item})
        for nid, note in snapshot['notes'].items():
            if note.get('memory_id') in snapshot['memories']:
                edges.append({'id': 'support:' + nid, 'source': 'AMGNote:' + nid,
                              'target': 'AMGMemory:' + note['memory_id'],
                              'label': 'SUPPORTS', 'kind': 'AMG_SUPPORTS', 'properties': {}})
        for index, item in enumerate(snapshot['events']):
            nodes.append({'id': f'AMGAudit:{index}', 'label': item.get('action', 'Audit'),
                          'kind': 'AMGAudit', 'properties': item})
        if any(snapshot[key] for key in ('nodes', 'memories', 'notes', 'events')):
            nodes.append({'id': 'AMGState:state', 'label': 'Workspace state',
                          'kind': 'AMGState', 'properties': {'documents': snapshot.get('documents', {})}})
    return nodes, edges


def graph_data(graph, *, include_internal=False, max_nodes=MAX_NODES, max_edges=MAX_EDGES):
    """Read only this workspace. Real Neo4j views use its actual nodes and edges.

    Counts precede display limits, so a large graph never silently appears smaller.
    IDs use Neo4j elementId rather than property IDs to avoid cross-label collisions.
    """
    if not 1 <= max_nodes <= MAX_NODES or not 1 <= max_edges <= MAX_EDGES:
        raise ValueError('Invalid graph display limit')
    graph_id = getattr(graph, 'graph_id', None)
    if graph_id and callable(getattr(graph, 'query', None)):
        where = 'n.graph_id=$graph_id' + ('' if include_internal else ' AND n:AMGEntity')
        counts = graph.query(f'MATCH (n) WHERE {where} '
                             'RETURN labels(n) AS labels, count(n) AS count', {'graph_id': graph_id})
        count_by_kind = Counter()
        for row in counts:
            label = next((value for value in row['labels'] if value.startswith('AMG')), 'Other')
            count_by_kind[label] += row['count']
        rows = graph.query(f'MATCH (n) WHERE {where} '
                           'RETURN elementId(n) AS element_id, labels(n) AS labels, properties(n) AS props '
                           'ORDER BY elementId(n) LIMIT $limit', {'graph_id': graph_id, 'limit': max_nodes})
        nodes = []
        for row in rows:
            props = row['props']
            kind = next((label for label in row['labels'] if label.startswith('AMG')), 'Other')
            label = props.get('name') or props.get('source_filename') or props.get('action') or props.get('content') or kind
            # The full state payload can be enormous. It is already available via
            # stage inspection and is not needed to identify the graph node.
            properties = {key: value for key, value in props.items() if key != 'payload'}
            nodes.append({'id': row['element_id'], 'label': str(label)[:70],
                          'kind': kind, 'properties': properties})
        relationship_where = ('a.graph_id=$graph_id AND b.graph_id=$graph_id' +
                              ('' if include_internal else ' AND a:AMGEntity AND b:AMGEntity AND type(r)="AMG_FACT"'))
        edge_counts = graph.query(f'MATCH (a)-[r]->(b) WHERE {relationship_where} '
                                  'RETURN count(r) AS count', {'graph_id': graph_id})
        edge_rows = graph.query(f'MATCH (a)-[r]->(b) WHERE {relationship_where} '
                                'AND elementId(a) IN $node_ids AND elementId(b) IN $node_ids '
                                'RETURN elementId(r) AS element_id, elementId(a) AS source, '
                                'elementId(b) AS target, type(r) AS kind, properties(r) AS props '
                                'ORDER BY elementId(r) LIMIT $limit',
                                {'graph_id': graph_id, 'node_ids': [node['id'] for node in nodes], 'limit': max_edges})
        edges = [{'id': row['element_id'], 'source': row['source'], 'target': row['target'],
                  'label': row['props'].get('relation_type') or row['kind'],
                  'kind': row['kind'], 'properties': row['props']} for row in edge_rows]
        node_count, edge_count = sum(count_by_kind.values()), sum(row['count'] for row in edge_counts)
        backend = 'Neo4j'
    else:
        nodes, edges = _local_projection(graph, include_internal)
        count_by_kind = Counter(node['kind'] for node in nodes)
        node_count, edge_count = len(nodes), len(edges)
        nodes = nodes[:max_nodes]
        node_ids = {node['id'] for node in nodes}
        edges = [edge for edge in edges if edge['source'] in node_ids and edge['target'] in node_ids][:max_edges]
        backend = 'Local graph (Neo4j projection preview)'
    return {'nodes': nodes, 'edges': edges, 'counts': dict(count_by_kind),
            'total_nodes': node_count, 'total_edges': edge_count,
            'truncated': node_count > len(nodes) or edge_count > len(edges), 'backend': backend}


def graph_html(data):
    """Escape data for a script context and use textContent for all record values."""
    payload = json.dumps(data, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return _HTML.replace('__GRAPH_DATA__', payload)


def show_graph(st, graph, *, include_internal=None):
    st.subheader('Stored graph')
    if include_internal is None:
        include_internal = st.radio('Graph view', ['Entities', 'All stored nodes'], horizontal=True,
                                    key='developer-graph-mode') == 'All stored nodes'
    try:
        data = graph_data(graph, include_internal=include_internal)
    except Exception:
        st.error('The graph could not be read. Check the database connection and retry.')
        return
    st.caption(f"{data['backend']} · {data['total_nodes']} nodes · {data['total_edges']} relationships")
    if include_internal:
        st.caption(' · '.join(f'{kind.removeprefix("AMG")}: {count}' for kind, count in data['counts'].items()))
        st.caption('Neo4j also stores source notes, memories, audit records and workspace state. '
                   'These are separate from extracted entities; support links are separate from extracted relationships.')
    if data['truncated']:
        st.warning(f"Showing {len(data['nodes'])} of {data['total_nodes']} nodes and "
                   f"{len(data['edges'])} of {data['total_edges']} relationships. Download the snapshot for the displayed records.")
    if not data['nodes']:
        st.info('No graph nodes yet. Upload a document to create them.')
        return
    import streamlit.components.v1 as components
    components.html(graph_html(data), height=590, scrolling=False)
    st.download_button('Download displayed graph', json.dumps(data, ensure_ascii=False, indent=2),
                       file_name='graph-snapshot.json', mime='application/json', key='dev-graph-download')


_HTML = r'''<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;font:13px system-ui,sans-serif;color:#d8e4f2;background:#101925}
.toolbar{padding:10px 12px;display:flex;align-items:center;gap:8px;border-bottom:1px solid #263447}
button{background:#26364a;color:#e8eff8;border:1px solid #3b506a;border-radius:6px;padding:6px 12px;cursor:pointer}
.hint{margin-left:auto;color:#a6b7ca;font-size:12px}#canvas{width:100%;height:430px;display:block;touch-action:none;cursor:grab}
#details{height:108px;overflow:auto;border-top:1px solid #263447;padding:10px 14px;margin:0;white-space:pre-wrap;font:12px ui-monospace,monospace}
.node{cursor:pointer}.node text{fill:#e4edf7;font-size:11px;paint-order:stroke;stroke:#101925;stroke-width:3px;pointer-events:none}
.edge text{fill:#adbed1;font-size:10px;paint-order:stroke;stroke:#101925;stroke-width:3px}
.edge path{stroke:#607994;stroke-width:1.5;fill:none}.node circle{stroke:#101925;stroke-width:2px}
</style></head><body><div class="toolbar"><button id="fit">Fit</button><button id="plus">+</button><button id="minus">−</button><span class="hint">Drag nodes · Drag background to pan · Scroll to zoom · Click to inspect</span></div>
<svg id="canvas" aria-label="Interactive stored graph" role="img"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="#607994"/></marker></defs><g id="viewport"></g></svg>
<pre id="details">Select a node or relationship to inspect its stored properties.</pre><script>
'use strict';const data=__GRAPH_DATA__;const svg=document.getElementById('canvas'),vp=document.getElementById('viewport'),details=document.getElementById('details');
const NS='http://www.w3.org/2000/svg',palette={AMGEntity:'#63b3ed',AMGMemory:'#ba98f5',AMGNote:'#66d5b1',AMGAudit:'#f5ba68',AMGState:'#e68db7'};
let width=svg.clientWidth||800,height=430,zoom=1,tx=0,ty=0,drag=null,moved=false;
const nodes=data.nodes.map((n,i)=>({...n,x:width/2+Math.cos(i*2*Math.PI/data.nodes.length)*Math.min(170,width/3),y:height/2+Math.sin(i*2*Math.PI/data.nodes.length)*160})),byId=new Map(nodes.map(n=>[n.id,n]));
const edges=data.edges.filter(e=>byId.has(e.source)&&byId.has(e.target));
// Bounded layout calculation; disconnected provenance records remain visible.
for(let step=0;step<80;step++){for(let i=0;i<nodes.length;i++){const a=nodes[i];let fx=(width/2-a.x)*.002,fy=(height/2-a.y)*.002;for(let j=0;j<nodes.length;j++){if(i===j)continue;const b=nodes[j],dx=a.x-b.x,dy=a.y-b.y,d=Math.max(40,dx*dx+dy*dy);fx+=dx*250/d;fy+=dy*250/d;}a.x+=Math.max(-8,Math.min(8,fx));a.y+=Math.max(-8,Math.min(8,fy));}for(const e of edges){const a=byId.get(e.source),b=byId.get(e.target),dx=b.x-a.x,dy=b.y-a.y,dist=Math.max(1,Math.hypot(dx,dy)),f=(dist-120)*.015;a.x+=dx/dist*f;a.y+=dy/dist*f;b.x-=dx/dist*f;b.y-=dy/dist*f;}}
function el(tag,attrs,parent){const item=document.createElementNS(NS,tag);for(const [key,val]of Object.entries(attrs||{}))item.setAttribute(key,val);if(parent)parent.appendChild(item);return item;}
function inspect(record){details.textContent=JSON.stringify({type:record.kind,label:record.label,id:record.id,properties:record.properties},null,2);}
const edgeEls=edges.map(e=>{const g=el('g',{'class':'edge'},vp),path=el('path',{'marker-end':'url(#arrow)'},g),label=el('text',{'text-anchor':'middle'},g);label.textContent=e.label;g.style.cursor='pointer';g.addEventListener('click',()=>inspect(e));return{e,path,label};});
const nodeEls=nodes.map(n=>{const g=el('g',{'class':'node'},vp);el('circle',{r:16,fill:palette[n.kind]||'#94a3b8'},g);const label=el('text',{y:32,'text-anchor':'middle'},g);label.textContent=n.label.length>28?n.label.slice(0,26)+'…':n.label;const title=el('title',{},g);title.textContent=n.kind+': '+n.label;g.addEventListener('pointerdown',ev=>{ev.stopPropagation();drag={node:n,x:ev.clientX,y:ev.clientY};moved=false;svg.setPointerCapture(ev.pointerId);});g.addEventListener('click',()=>{if(!moved)inspect(n);});return{n,g};});
function draw(){vp.setAttribute('transform',`translate(${tx},${ty}) scale(${zoom})`);for(const{n,g}of nodeEls)g.setAttribute('transform',`translate(${n.x},${n.y})`);for(const{e,path,label}of edgeEls){const a=byId.get(e.source),b=byId.get(e.target),dx=b.x-a.x,dy=b.y-a.y,d=Math.max(1,Math.hypot(dx,dy)),x1=a.x+dx/d*18,y1=a.y+dy/d*18,x2=b.x-dx/d*20,y2=b.y-dy/d*20;if(a===b){path.setAttribute('d',`M${a.x-12},${a.y-12}C${a.x-70},${a.y-80} ${a.x+70},${a.y-80} ${a.x+12},${a.y-12}`);label.setAttribute('x',a.x);label.setAttribute('y',a.y-60);}else{path.setAttribute('d',`M${x1},${y1}L${x2},${y2}`);label.setAttribute('x',(a.x+b.x)/2);label.setAttribute('y',(a.y+b.y)/2-7);}}}
function fit(){if(!nodes.length)return;const xs=nodes.map(n=>n.x),ys=nodes.map(n=>n.y),minX=Math.min(...xs)-70,maxX=Math.max(...xs)+70,minY=Math.min(...ys)-45,maxY=Math.max(...ys)+50;zoom=Math.min(1.8,width/(maxX-minX),height/(maxY-minY));tx=(width-(minX+maxX)*zoom)/2;ty=(height-(minY+maxY)*zoom)/2;draw();}
function scale(factor,cx=width/2,cy=height/2){const old=zoom;zoom=Math.max(.1,Math.min(5,zoom*factor));tx=cx-(cx-tx)*zoom/old;ty=cy-(cy-ty)*zoom/old;draw();}
svg.addEventListener('pointerdown',ev=>{drag={x:ev.clientX,y:ev.clientY};moved=false;svg.setPointerCapture(ev.pointerId);});
svg.addEventListener('pointermove',ev=>{if(!drag)return;const dx=ev.clientX-drag.x,dy=ev.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>2)moved=true;if(drag.node){drag.node.x+=dx/zoom;drag.node.y+=dy/zoom;}else{tx+=dx;ty+=dy;}drag.x=ev.clientX;drag.y=ev.clientY;draw();});
svg.addEventListener('pointerup',ev=>{if(drag&&drag.node&&!moved)inspect(drag.node);drag=null;});svg.addEventListener('pointercancel',()=>drag=null);
svg.addEventListener('wheel',ev=>{ev.preventDefault();const rect=svg.getBoundingClientRect();scale(ev.deltaY>0?.9:1.1,ev.clientX-rect.left,ev.clientY-rect.top);},{passive:false});
document.getElementById('fit').onclick=fit;document.getElementById('plus').onclick=()=>scale(1.2);document.getElementById('minus').onclick=()=>scale(1/1.2);
new ResizeObserver(()=>{width=svg.clientWidth||800;fit();}).observe(svg);fit();
</script></body></html>'''
