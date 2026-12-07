"""Archive one old Chroma collection ONLY when its Neo4j workspace is empty.

Run with the app stopped after a deliberate graph reset. No records are deleted;
the archive name is recorded on the VM for restoration if needed.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import chromadb
from neo4j import GraphDatabase

scope = os.environ['NEO4J_GRAPH_ID']
name = os.environ['CHROMA_COLLECTION']
if scope != name:
    raise SystemExit('Graph and collection scopes differ; no changes made.')
with GraphDatabase.driver(os.environ['NEO4J_URI'],
        auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD'])) as driver:
    with driver.session(database=os.environ['NEO4J_DATABASE']) as session:
        count = session.run('MATCH (n {graph_id:$scope}) RETURN count(n) AS count', scope=scope).single()['count']
if count:
    raise SystemExit('Neo4j workspace is not empty; no Chroma changes made.')
client = chromadb.PersistentClient(path=os.environ['CHROMA_PATH'])
try:
    collection = client.get_collection(name, embedding_function=None)
except chromadb.errors.NotFoundError:
    print(json.dumps({'archived': False, 'reason': 'No existing collection'}))
else:
    count = collection.count()
    if count:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        archive = name + '_archive_' + stamp
        collection.modify(name=archive)
        record = {'original_collection': name, 'archived_collection': archive, 'records': count,
                  'reason': 'User cleared Neo4j for a fresh prototype graph', 'deleted': False}
        folder = Path('/app/data/storage_archives')
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (stamp + '.json')).write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(json.dumps(record))
    else:
        print(json.dumps({'archived': False, 'reason': 'Collection is already empty'}))
