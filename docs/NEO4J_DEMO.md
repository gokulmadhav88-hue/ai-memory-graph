# Show the graph in Neo4j

First upload a document in the app and click **Read documents**. Wait for ingestion to finish. The workspace is empty after the prototype tests, so there are no nodes to display until you upload a file.

Open your database in **Neo4j Aura → Query**. Run this to display the entities and connections:

```cypher
MATCH (a:AMGEntity {graph_id: 'aws_memory_graph'})
OPTIONAL MATCH (a)-[r:AMG_FACT]->(b:AMGEntity {graph_id: 'aws_memory_graph'})
RETURN a, r, b
LIMIT 200;
```

Select a relationship to inspect `relation_type`, such as `MANAGED_BY` or `WORKS_FOR`. To show its meaning as a table:

```cypher
MATCH (a:AMGEntity {graph_id: 'aws_memory_graph'})-[r:AMG_FACT]->(b)
RETURN a.name AS subject, r.relation_type AS relationship, b.name AS object;
```

## Start fresh again

For a complete reset of this project's Neo4j graph and active Chroma collection, run in Ubuntu:

```bash
cd ~/working_project
sudo docker compose -f compose.aws.free.yaml stop app
sudo docker compose -f compose.aws.free.yaml run --rm --no-deps app python tools/workspace_storage.py reset --workspace aws_memory_graph
sudo docker compose -f compose.aws.free.yaml up -d --no-deps app
```

This deletes the current project's uploaded knowledge from both active stores. Download your reports first. Reload the application afterward.

If you specifically need the Neo4j-only clear query, it is:

```cypher
MATCH (n {graph_id: 'aws_memory_graph'}) DETACH DELETE n;
```

Clearing only Neo4j does not clear Chroma. Use the complete reset above when preparing a fresh test, so old vector records cannot remain.
