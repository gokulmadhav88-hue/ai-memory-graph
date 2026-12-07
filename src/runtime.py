"""Build one shared set of stores and per-agent clients."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
from threading import RLock

from src import llm_client
from src.ingestion.extraction_agent import ExtractionAgent
from src.ingestion.graph_agent import GraphAgent, MemoryStore
from src.ingestion.pipeline import IngestionPipeline
from src.pipeline import QueryPipeline
from src.stores.errors import StoreError
from src.settings import Settings
from src.performance import cpu_query_mode

ROOT = Path(__file__).resolve().parents[1]
_DEMO_STORES = {}
_DEMO_LOCK = RLock()
_WORKSPACE_LOCKS = {}


def _langgraph_available():
    try:
        from langgraph.graph import StateGraph  # noqa: F401 -- validate optional runtime dependencies
    except ImportError:
        return False
    return True


def resolve_workflow_engine(engine=None):
    """Choose orchestration without mutating process-wide environment settings."""
    configured = engine if engine is not None else (os.getenv('PIPELINE_ENGINE') or 'auto')
    if not isinstance(configured, str) or configured.strip().lower() not in ('auto', 'direct', 'langgraph'):
        raise ValueError('PIPELINE_ENGINE must be auto, direct or langgraph')
    configured = configured.strip().lower()
    if configured != 'auto':
        return configured
    if cpu_query_mode():
        return 'direct'
    return 'langgraph' if _langgraph_available() else 'direct'


class _ScopedPipeline:
    """Reject a stale/login-switched pipeline before reading private data."""
    def __init__(self, runtime, pipeline):
        self._runtime = runtime
        self._pipeline = pipeline

    def __getattr__(self, name):
        attr = getattr(self._pipeline, name)
        if name not in ('ingest_document', 'answer_question'):
            return attr

        def guarded(*args, **kwargs):
            with self._runtime._workspace_lock:
                self._runtime._assert_current()
                return attr(*args, **kwargs)
        return guarded


@dataclass
class Runtime:
    graph_store: object
    vector_store: object
    ingestion: IngestionPipeline
    query: QueryPipeline
    demo: bool = False
    clients: dict = field(default_factory=dict)
    account_store: object = None
    user_id: str | None = None
    workspace_id: str | None = None
    storage_namespace: str | None = None
    _workspace_lock: object = field(default_factory=RLock)
    workflow_engine: str = 'direct'

    def _assert_current(self, *, allow_deleting=False):
        if self.account_store is None:
            return
        from src.accounts import WorkspaceAccessError
        workspace = self.account_store.get_workspace(self.user_id, self.workspace_id)
        if workspace['storage_namespace'] != self.storage_namespace:
            raise WorkspaceAccessError('Workspace changed. Reopen it before continuing.')
        if workspace['status'] != 'active' and not allow_deleting:
            raise WorkspaceAccessError('Workspace deletion is incomplete. Retry deletion before continuing.')

    def delete_workspace_data(self):
        """Clear this owner's graph, index and conversation; failures stay retryable.

        Open a new runtime after success. Namespace rotation prevents an old tab
        from resurrecting the deleted graph or reading its prior conversation.
        """
        if self.account_store is None:
            raise ValueError('Workspace deletion requires an authenticated workspace')
        with self._workspace_lock:
            self._assert_current(allow_deleting=True)
            self.account_store.mark_deleting(self.user_id, self.workspace_id)
            # Delete vectors first. If Neo4j fails, the deleting marker prevents
            # answers/ingestion until this idempotent operation is retried.
            if self.demo:
                self.vector_store.records.clear()
                self.vector_store._commit()
                with self.graph_store.lock:
                    self.graph_store.restore(MemoryStore().snapshot())
                    self.graph_store.commit()
            else:
                self.vector_store.delete_all()
                self.graph_store.delete_all()
            self.account_store.finish_deleting(self.user_id, self.workspace_id)

    def delete_document(self, doc_id):
        """Delete one file and its graph contribution, retaining other files."""
        with self._workspace_lock:
            self._assert_current()
            with self.graph_store.lock:
                self.graph_store.refresh()
                exists = doc_id in self.graph_store.documents
                # Persist a cleanup outbox before removing vectors. A failure
                # remains recoverable through the ordinary indexing retry.
                if exists:
                    ids = [nid for nid, note in self.graph_store.notes.items() if note['doc_id'] == doc_id]
                    ids += self.graph_store.documents[doc_id].get('vector_delete_note_ids', [])
                    before = self.graph_store.snapshot()
                    try:
                        self.graph_store.delete_document(doc_id)
                        self.graph_store.documents[doc_id] = {'status': 'deleting', 'content_hash': '',
                                                             'vector_delete_note_ids': list(dict.fromkeys(ids))}
                        self.graph_store.commit()
                    except Exception:
                        self.graph_store.restore(before)
                        raise
                # Also retry cleanup when graph deletion succeeded previously
                # but either vector or account-catalog cleanup failed.
                self.vector_store.delete_document(doc_id)
                if exists:
                    before = self.graph_store.snapshot()
                    try:
                        self.graph_store.documents.pop(doc_id, None)
                        self.graph_store.commit()
                    except Exception:
                        self.graph_store.restore(before)
                        raise
            if self.account_store:
                self.account_store.remove_document(self.user_id, self.workspace_id, doc_id)
            return exists

    def delete_chat(self):
        """Delete this chat's scoped graph/index first, then its empty catalog."""
        with self._workspace_lock:
            self.delete_workspace_data()
            fresh = self.account_store.get_workspace(self.user_id, self.workspace_id)
            self.account_store.remove_empty_workspace(self.user_id, self.workspace_id,
                expected_namespace=fresh['storage_namespace'])

    def close(self):
        try:
            self.graph_store.close()
        finally:
            for client in self.clients.values():
                close = getattr(client, 'close', None)
                if callable(close):
                    close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def create_runtime(*, demo=False, data_path=None, graph_id=None, collection_name=None,
                   user_id=None, workspace_id=None, account_store=None, engine=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env', override=False)
    settings = Settings.from_env()
    namespace = None
    workspace_lock = RLock()
    if user_id is not None or workspace_id is not None or account_store is not None:
        if user_id is None or workspace_id is None:
            raise ValueError('Both user_id and workspace_id are required')
        if graph_id is not None or collection_name is not None or data_path is not None:
            raise ValueError('Authenticated workspaces choose their own storage namespace')
        if account_store is None:
            from src.accounts import AccountStore
            account_store = AccountStore()
        workspace = account_store.get_workspace(user_id, workspace_id)
        if workspace['backend'] != ('demo' if demo else 'cloud'):
            raise ValueError('Workspace backend does not match runtime mode')
        namespace = workspace['storage_namespace']
        graph_id = collection_name = namespace
        if demo:
            data_path = account_store.path.parent / 'workspaces' / namespace / 'demo'
        with _DEMO_LOCK:
            workspace_lock = _WORKSPACE_LOCKS.setdefault((str(account_store.path.resolve()), workspace_id), RLock())
    search = None
    if settings.enable_web_search and not demo:
        def search(query):
            # Provider validation belongs to the selected web route. Missing
            # search credentials must not prevent uploads or private answers.
            from src.web_search import configured_search
            return configured_search()(query)
    engine = resolve_workflow_engine(engine)
    from src.ingestion.parser import config
    config.ENABLE_OCR = settings.enable_ocr
    clients = {}
    if demo:
        from src.demo import DemoLLM, LocalSearchStore
        base = Path(data_path) if data_path else ROOT / 'data' / 'demo'
        with _DEMO_LOCK:
            key = str(base.resolve())
            if key not in _DEMO_STORES:
                _DEMO_STORES[key] = (MemoryStore(base / 'memory_store.json'),
                                    LocalSearchStore(base / 'search.json'))
            graph, vector = _DEMO_STORES[key]
        clients = {a: DemoLLM(a) for a in ('query', 'reasoning', 'critic', 'extraction', 'graph')}
    else:
        if os.getenv('LLM_FAKE', '0').lower() in ('1', 'true', 'yes', 'on'):
            raise StoreError('LLM_FAKE is for scripted tests. Use the separate demo mode for the app.')
        provider = (os.getenv('LLM_PROVIDER') or 'openai').strip().lower()
        for a in ('query', 'reasoning', 'critic', 'extraction', 'graph'):
            selected = (os.getenv(f'{a.upper()}_PROVIDER') or provider).strip().lower()
            key = {'openai': 'OPENAI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY'}.get(selected)
            if key and not os.getenv(key):
                raise StoreError(f'Set {key} in .env for the {a} agent')
        from src.stores.neo4j_store import Neo4jStore
        from src.stores.vector_store import VectorStore
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        clients = {a: llm_client.for_agent(a) for a in ('query', 'reasoning', 'critic', 'extraction', 'graph')}
        graph = Neo4jStore(graph_id=graph_id) if graph_id is not None else Neo4jStore()
    try:
        if not demo:
            graph.connect()
            chroma_path = Path(os.getenv('CHROMA_PATH') or 'data/chroma')
            if not chroma_path.is_absolute():
                chroma_path = ROOT / chroma_path
            vector = VectorStore(persist_path=str(chroma_path),
                                 collection_name=collection_name or os.getenv('CHROMA_COLLECTION') or 'memory_graph',
                                 embedding_function=DefaultEmbeddingFunction())
        writer = GraphAgent(graph, vector, llm=clients['graph'])
        ingestion = IngestionPipeline(ExtractionAgent(clients['extraction']), writer)
        query_type = QueryPipeline
        if engine == 'langgraph':
            from src.orchestration import LangGraphQueryPipeline, LangGraphIngestionPipeline
            query_type = LangGraphQueryPipeline
            ingestion = LangGraphIngestionPipeline(ingestion)
        runtime = Runtime(graph, vector, ingestion,
                       query_type(graph, vector, query_llm=clients['query'],
                                     reasoning_llm=clients['reasoning'], critic_llm=clients['critic'],
                                     top_k=settings.top_k, graph_depth=settings.graph_depth,
                                     min_score=settings.min_score, max_graph_facts=settings.max_graph_facts,
                                     max_retries=settings.max_retries,
                                     allow_external=settings.enable_web_search and not demo,
                                     search=search), demo, clients,
                          account_store, user_id, workspace_id, namespace, workspace_lock)
        if account_store is not None:
            runtime.ingestion = _ScopedPipeline(runtime, runtime.ingestion)
            runtime.query = _ScopedPipeline(runtime, runtime.query)
        runtime.workflow_engine = engine
        return runtime
    except Exception:
        graph.close()
        for client in clients.values():
            close = getattr(client, 'close', None)
            if callable(close):
                close()
        raise
