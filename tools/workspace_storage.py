"""Inspect/reset one configured workspace without constructing any LLM or embedder.

Run via Docker Compose with .env loaded. Stop the app before reset. Reset is
idempotent but is not atomic across Neo4j and Chroma; retry before restarting app
if either service fails. No other namespace or collection is deleted.
"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('inspect', 'reset'))
    p.add_argument('--workspace', required=True, help='Must match both configured graph and Chroma scopes')
    args = p.parse_args()
    graph_id = os.getenv('NEO4J_GRAPH_ID')
    collection_name = os.getenv('CHROMA_COLLECTION')
    if not graph_id or graph_id != args.workspace or collection_name != args.workspace:
        raise SystemExit('Workspace must match NEO4J_GRAPH_ID and CHROMA_COLLECTION. No changes made.')
    from neo4j import GraphDatabase
    import chromadb
    client = chromadb.PersistentClient(path=os.environ['CHROMA_PATH'])
    driver = GraphDatabase.driver(os.environ['NEO4J_URI'],
        auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']))
    try:
        driver.verify_connectivity()
        with driver.session(database=os.environ['NEO4J_DATABASE']) as session:
            if args.action == 'reset':
                session.execute_write(lambda tx: tx.run(
                    'MATCH (n {graph_id:$scope}) DETACH DELETE n', scope=graph_id).consume())
                try:
                    client.delete_collection(collection_name)
                except chromadb.errors.NotFoundError:
                    pass
            labels = session.execute_read(lambda tx: tx.run(
                'MATCH (n {graph_id:$scope}) RETURN labels(n) AS labels, count(*) AS count',
                scope=graph_id).data())
            facts = session.execute_read(lambda tx: tx.run(
                'MATCH (a:AMGEntity {graph_id:$scope})-[r:AMG_FACT]->(b:AMGEntity {graph_id:$scope}) '
                'RETURN a.name AS subject, r.relation_type AS relation, b.name AS object LIMIT 10',
                scope=graph_id).data())
            rows, count = [], 0
            try:
                collection = client.get_collection(collection_name, embedding_function=None)
                count = collection.count()
                sample = collection.get(limit=3, include=['documents', 'metadatas', 'embeddings'])
                for index, nid in enumerate(sample['ids']):
                    embedding = sample['embeddings'][index]
                    rows.append({'note_id': nid, 'text_preview': sample['documents'][index][:240],
                                 'metadata': sample['metadatas'][index], 'embedding_dimensions': len(embedding)})
            except chromadb.errors.NotFoundError:
                pass
            matched = session.execute_read(lambda tx: tx.run(
                'MATCH (n:AMGNote {graph_id:$scope}) WHERE n.id IN $ids RETURN n.id AS note_id',
                scope=graph_id, ids=[r['note_id'] for r in rows]).data())
            print(json.dumps({'workspace': graph_id, 'action': args.action,
                'neo4j_node_counts': labels, 'neo4j_fact_sample': facts,
                'chroma_records': count, 'chroma_sample': rows,
                'sampled_vector_ids_found_in_neo4j': [r['note_id'] for r in matched],
                'scope_note': 'Read-back of persisted stores; ID comparison is a sample, not a full audit.'}, indent=2))
    finally:
        driver.close()


if __name__ == '__main__':
    main()
