"""Clear one benchmark namespace without loading an LLM or embedding model."""
import os
import re


def clear_namespace(namespace):
    if not re.fullmatch(r'web_bench_[0-9a-f]{20}', namespace):
        raise ValueError('Only a named benchmark workspace can be cleared')
    from neo4j import GraphDatabase
    import chromadb
    client = chromadb.PersistentClient(path=os.environ['CHROMA_PATH'])
    driver = GraphDatabase.driver(os.environ['NEO4J_URI'],
        auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']), connection_timeout=10)
    try:
        driver.verify_connectivity()
        with driver.session(database=os.environ.get('NEO4J_DATABASE', 'neo4j')) as session:
            session.execute_write(lambda tx: tx.run(
                'MATCH (n {graph_id:$scope}) DETACH DELETE n', scope=namespace).consume())
            try:
                client.delete_collection(namespace)
            except chromadb.errors.NotFoundError:
                pass
            row = session.execute_read(lambda tx: tx.run(
                'MATCH (n {graph_id:$scope}) RETURN count(n) AS count', scope=namespace).single())
            if row['count'] != 0:
                raise ValueError('Graph cleanup is incomplete; retry clearing this test')
            try:
                if client.get_collection(namespace, embedding_function=None).count():
                    raise ValueError('Vector cleanup is incomplete; retry clearing this test')
            except chromadb.errors.NotFoundError:
                pass
    finally:
        driver.close()
    return {'namespace': namespace, 'neo4j_nodes_remaining': 0, 'chroma_records_remaining': 0}
