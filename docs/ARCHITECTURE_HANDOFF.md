# How information moves through the current project

## Ingestion (building memory)

```mermaid
flowchart LR
    U[Upload a supported document] --> P[Parser: read, clean, chunk]
    P --> N[Chunks with document / section / page provenance]
    N --> E[Extraction agent: structured notes]
    E --> G[Graph agent: resolve entities and evolve facts]
    G --> T[Atomic Neo4j commit]
    T --> D[(Neo4j: notes, entities, relationships)]
    T --> O[Persistent vector outbox]
    O --> B[Local MiniLM embedding function]
    B --> C[(Persistent Chroma: vectors + note IDs)]
    O -. retry failed indexing .-> O
```

The two stores share note IDs and document provenance. Neo4j commits graph memory
first, with pending-index metadata; Chroma is synchronized by the outbox. This is
recoverable eventual synchronization, not a distributed transaction across both
databases. Failed extraction/replacement preserves the committed previous version.

## Questions (using memory)

```mermaid
flowchart LR
    Q[Question + limited history] --> A[Query agent: plan search]
    A --> R[Retrieval agent: graph + vector evidence]
    D[(Neo4j)] --> R
    C[(Chroma)] --> R
    R --> W[Reasoning agent: cited draft]
    W --> K[Critic + deterministic validators]
    K -->|supported| F[Answer + original-source citations]
    K -->|need more evidence, budget remains| X[Refine search, increase top-k]
    X --> R
    K -->|unsupported after retry budget| I[Insufficient-evidence response]
```

Query, extraction, graph, reasoning, and critic can all use the same local Qwen3
model through the shared Ollama client. Retrieval is database/search code and does
not require its own LLM. Chroma's embedding model is a separate model.

LangGraph is the workflow controller; Neo4j stores knowledge relationships. The
optional controller creates actual query nodes with a conditional retry edge.
It does not make the five agents run concurrently, train them, or replace Neo4j.
The existing direct controller remains available and uses the same algorithms.

## Future parser extension (not implemented)

Audio -> transcription with speaker/timestamps -> text segments -> Chunk contract.
Video -> audio transcription + selected frame/OCR descriptions -> time-linked
segments -> Chunk contract. Preserve timestamps/frame IDs in source provenance,
then evaluate extraction, retrieval and citations on multimodal fixtures before
calling the feature complete. Current figure parsing is not video understanding.
