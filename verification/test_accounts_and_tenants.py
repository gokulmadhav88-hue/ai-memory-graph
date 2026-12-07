"""Persistent identity, ownership, isolated retrieval and scoped cleanup."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from src.accounts import AccountStore, WorkspaceAccessError
from src.runtime import create_runtime
from src.ingestion.graph_agent import MemoryStore
from src.stores.errors import StoreError
from src.stores.neo4j_store import Neo4jStore
from src.stores.vector_store import VectorStore


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    return AccountStore(tmp_path / 'accounts.sqlite3')


def test_admin_is_hashed_and_bootstrap_never_resets_existing_credentials(catalog):
    admin = catalog.bootstrap_admin()
    assert catalog.authenticate('ADMIN', 'admin') == admin
    assert catalog.authenticate('admin', 'wrong') is None
    assert catalog.authenticate('nobody', 'admin') is None
    with sqlite3.connect(catalog.path) as db:
        stored = db.execute('SELECT password_hash FROM users').fetchone()[0]
    assert stored.startswith('pbkdf2_sha256$310000$') and stored != 'admin'
    assert catalog.bootstrap_admin() == admin
    with sqlite3.connect(catalog.path) as db:
        assert db.execute('SELECT password_hash FROM users').fetchone()[0] == stored


def test_catalog_restores_messages_documents_and_stable_workspace(catalog):
    user = catalog.bootstrap_admin()['user_id']
    workspace = catalog.ensure_default_workspace(user)
    messages = [{'role': 'user', 'content': 'Saved question'},
                {'role': 'assistant', 'content': 'Saved answer', 'response': {'answer_text': 'Saved answer'}}]
    catalog.save_messages(user, workspace['workspace_id'], messages)
    catalog.record_document(user, workspace['workspace_id'], 'atlas', 'atlas.txt', 123,
                            metadata={'status': 'ingested'})
    reopened = AccountStore(catalog.path)
    assert reopened.authenticate('admin', 'admin')['user_id'] == user
    assert reopened.ensure_default_workspace(user) == workspace
    assert reopened.load_messages(user, workspace['workspace_id']) == messages
    assert reopened.usage(user, workspace['workspace_id']) == {'documents': 1, 'source_bytes': 123}
    assert reopened.list_documents(user, workspace['workspace_id'])[0]['metadata']['status'] == 'ingested'
    catalog.record_document(user, workspace['workspace_id'], 'atlas', 'atlas.txt', 200)
    assert catalog.usage(user, workspace['workspace_id'])['source_bytes'] == 200


def test_changed_password_survives_bootstrap_and_restart(catalog):
    user = catalog.bootstrap_admin()
    catalog.set_password('admin', 'longer-unique-password')
    reopened = AccountStore(catalog.path)
    assert reopened.bootstrap_admin() == user
    assert reopened.authenticate('admin', 'admin') is None
    assert reopened.authenticate('admin', 'longer-unique-password') == user


def test_clear_chat_keeps_documents_namespace_and_other_chat(catalog):
    user = catalog.bootstrap_admin()['user_id']
    first = catalog.ensure_default_workspace(user)
    other = catalog.create_workspace(user, 'Other chat')
    turn = [{'role': 'user', 'content': 'Remember this'}]
    for workspace in (first, other):
        catalog.append_messages(user, workspace['workspace_id'], turn)
    catalog.record_document(user, first['workspace_id'], 'atlas', 'atlas.txt', 123)
    catalog.save_messages(user, first['workspace_id'], [],
                          expected_namespace=first['storage_namespace'])
    assert catalog.load_messages(user, first['workspace_id']) == []
    assert catalog.get_workspace(user, first['workspace_id']) == first
    assert catalog.usage(user, first['workspace_id']) == {'documents': 1, 'source_bytes': 123}
    assert catalog.load_messages(user, other['workspace_id']) == turn
    with pytest.raises(WorkspaceAccessError):
        catalog.save_messages(user, first['workspace_id'], [], expected_namespace='stale')


def test_backend_and_owner_namespaces_are_distinct_and_cannot_be_chosen_by_client(catalog):
    alice = catalog.create_user('alice', 'test-password')['user_id']
    bob = catalog.create_user('bob', 'test-password')['user_id']
    a = catalog.ensure_default_workspace(alice, backend='demo')
    a_cloud = catalog.ensure_default_workspace(alice, backend='cloud')
    b = catalog.ensure_default_workspace(bob, backend='demo')
    assert len({a['storage_namespace'], a_cloud['storage_namespace'], b['storage_namespace']}) == 3
    assert catalog.list_workspaces(alice, backend='demo') == [a]
    with pytest.raises(WorkspaceAccessError):
        create_runtime(demo=True, user_id=bob, workspace_id=a['workspace_id'], account_store=catalog)
    with pytest.raises(ValueError, match='backend'):
        create_runtime(demo=True, user_id=alice, workspace_id=a_cloud['workspace_id'], account_store=catalog)
    with pytest.raises(ValueError, match='own storage namespace'):
        create_runtime(demo=True, user_id=alice, workspace_id=a['workspace_id'], account_store=catalog,
                       graph_id='someone-elses-graph')


def test_all_catalog_reads_and_writes_check_owner(catalog):
    alice = catalog.create_user('alice', 'test')['user_id']
    bob = catalog.create_user('bob', 'test')['user_id']
    wid = catalog.ensure_default_workspace(alice)['workspace_id']
    for operation in (
        lambda: catalog.get_workspace(bob, wid),
        lambda: catalog.load_messages(bob, wid),
        lambda: catalog.save_messages(bob, wid, []),
        lambda: catalog.append_messages(bob, wid, []),
        lambda: catalog.record_document(bob, wid, 'x', 'x.txt', 10),
        lambda: catalog.list_documents(bob, wid),
        lambda: catalog.usage(bob, wid),
        lambda: catalog.remove_document(bob, wid, 'x'),
        lambda: catalog.mark_deleting(bob, wid),
        lambda: catalog.finish_deleting(bob, wid),
    ):
        with pytest.raises(WorkspaceAccessError):
            operation()


def _runtime(catalog, name):
    user = catalog.create_user(name, 'test')['user_id']
    workspace = catalog.ensure_default_workspace(user, backend='demo')
    return create_runtime(demo=True, user_id=user, workspace_id=workspace['workspace_id'], account_store=catalog)


def test_same_document_ids_and_entities_cannot_leak_between_users(catalog, tmp_path):
    alice, bob = _runtime(catalog, 'alice'), _runtime(catalog, 'bob')
    path = tmp_path / 'atlas.txt'
    path.write_text('Atlas is managed by Alice. This is a private project document.', encoding='utf-8')
    assert alice.ingestion.ingest_document(path)['status'] == 'ingested'
    path.write_text('Atlas is managed by Bob. This is another private project document.', encoding='utf-8')
    assert bob.ingestion.ingest_document(path)['status'] == 'ingested'
    assert {n['name'] for n in alice.graph_store.nodes.values()} == {'Atlas', 'Alice'}
    assert {n['name'] for n in bob.graph_store.nodes.values()} == {'Atlas', 'Bob'}
    assert 'Alice' in alice.query.answer_question('Who manages Atlas?')['answer_text']
    assert 'Alice' not in bob.query.answer_question('Who manages Atlas?')['answer_text']
    reopened = create_runtime(demo=True, user_id=alice.user_id, workspace_id=alice.workspace_id,
                              account_store=AccountStore(catalog.path))
    assert reopened.graph_store.snapshot() == alice.graph_store.snapshot()


def test_delete_document_removes_both_stores_and_keeps_other_sources(catalog, tmp_path):
    runtime = _runtime(catalog, 'alice')
    for filename, text in [('one.txt', 'Atlas is managed by Alice. This is the first private project.'),
                           ('two.txt', 'Beacon is managed by Alice. This is the second private project.')]:
        path = tmp_path / filename
        path.write_text(text, encoding='utf-8')
        assert runtime.ingestion.ingest_document(path)['status'] == 'ingested'
        catalog.record_document(runtime.user_id, runtime.workspace_id, path.stem, path.name, path.stat().st_size)
    assert runtime.delete_document('one')
    assert set(runtime.graph_store.documents) == {'two'}
    assert {n['name'] for n in runtime.graph_store.nodes.values()} == {'Beacon', 'Alice'}
    assert all(r['metadata']['doc_id'] == 'two' for r in runtime.vector_store.records.values())
    assert [r['doc_id'] for r in catalog.list_documents(runtime.user_id, runtime.workspace_id)] == ['two']


def test_workspace_delete_clears_both_stores_and_history_without_touching_other_user(catalog, tmp_path):
    alice, bob = _runtime(catalog, 'alice'), _runtime(catalog, 'bob')
    path = tmp_path / 'atlas.txt'
    path.write_text('Atlas is managed by Alice. Private project details are stored here.', encoding='utf-8')
    for runtime in (alice, bob):
        assert runtime.ingestion.ingest_document(path)['status'] == 'ingested'
        catalog.save_messages(runtime.user_id, runtime.workspace_id, [{'role': 'user', 'content': 'Hello'}])
        catalog.record_document(runtime.user_id, runtime.workspace_id, 'atlas', 'atlas.txt', 99)
    old_namespace = alice.storage_namespace
    alice.delete_workspace_data()
    assert not alice.graph_store.notes and not alice.vector_store.records
    assert catalog.load_messages(alice.user_id, alice.workspace_id) == []
    assert catalog.usage(alice.user_id, alice.workspace_id) == {'documents': 0, 'source_bytes': 0}
    assert bob.graph_store.notes and bob.vector_store.records
    assert catalog.load_messages(bob.user_id, bob.workspace_id)
    assert catalog.get_workspace(alice.user_id, alice.workspace_id)['storage_namespace'] != old_namespace
    with pytest.raises(WorkspaceAccessError, match='changed'):
        alice.query.answer_question('Who manages Atlas?')
    with pytest.raises(WorkspaceAccessError, match='changed'):
        alice.ingestion.ingest_document(path)
    reopened = create_runtime(demo=True, user_id=alice.user_id, workspace_id=alice.workspace_id, account_store=catalog)
    assert not reopened.graph_store.notes and not reopened.vector_store.records


def test_failed_deletion_blocks_answers_and_can_be_retried(catalog, tmp_path, monkeypatch):
    runtime = _runtime(catalog, 'alice')
    path = tmp_path / 'atlas.txt'
    path.write_text('Atlas is managed by Alice. This document should be deleted.', encoding='utf-8')
    runtime.ingestion.ingest_document(path)
    original = runtime.vector_store._commit
    monkeypatch.setattr(runtime.vector_store, '_commit', lambda: (_ for _ in ()).throw(OSError('disk unavailable')))
    with pytest.raises(OSError):
        runtime.delete_workspace_data()
    assert catalog.get_workspace(runtime.user_id, runtime.workspace_id)['status'] == 'deleting'
    assert runtime.graph_store.notes
    with pytest.raises(WorkspaceAccessError, match='incomplete'):
        runtime.query.answer_question('Who manages Atlas?')
    monkeypatch.setattr(runtime.vector_store, '_commit', original)
    runtime.delete_workspace_data()
    assert catalog.get_workspace(runtime.user_id, runtime.workspace_id)['status'] == 'active'
    assert not runtime.graph_store.notes


def test_inflight_chat_and_upload_cannot_restore_data_after_other_tab_deletes(catalog):
    runtime = _runtime(catalog, 'alice')
    stale_namespace = runtime.storage_namespace
    stale_messages = [{'role': 'user', 'content': 'Private question before deletion'}]
    catalog.save_messages(runtime.user_id, runtime.workspace_id, stale_messages,
                          expected_namespace=stale_namespace)
    # The other tab finishes deleting while a model or parser is still running.
    runtime.delete_workspace_data()
    assert catalog.get_workspace(runtime.user_id, runtime.workspace_id)['status'] == 'active'
    with pytest.raises(WorkspaceAccessError, match='changed'):
        catalog.save_messages(runtime.user_id, runtime.workspace_id,
                              stale_messages + [{'role': 'assistant', 'content': 'Late answer'}],
                              expected_namespace=stale_namespace)
    with pytest.raises(WorkspaceAccessError, match='changed'):
        catalog.record_document(runtime.user_id, runtime.workspace_id, 'late', 'late.txt', 100,
                                expected_namespace=stale_namespace)
    with pytest.raises(WorkspaceAccessError, match='changed'):
        catalog.append_messages(runtime.user_id, runtime.workspace_id,
                                [{'role': 'assistant', 'content': 'Late appended answer'}],
                                expected_namespace=stale_namespace)
    assert catalog.load_messages(runtime.user_id, runtime.workspace_id) == []
    assert catalog.usage(runtime.user_id, runtime.workspace_id) == {'documents': 0, 'source_bytes': 0}
    new_namespace = catalog.get_workspace(runtime.user_id, runtime.workspace_id)['storage_namespace']
    catalog.save_messages(runtime.user_id, runtime.workspace_id, [{'role': 'user', 'content': 'New chat'}],
                          expected_namespace=new_namespace)
    catalog.record_document(runtime.user_id, runtime.workspace_id, 'new', 'new.txt', 50,
                            expected_namespace=new_namespace)
    assert catalog.load_messages(runtime.user_id, runtime.workspace_id)[0]['content'] == 'New chat'
    assert catalog.usage(runtime.user_id, runtime.workspace_id) == {'documents': 1, 'source_bytes': 50}


def test_concurrent_message_batches_append_without_overwriting_or_interleaving(catalog):
    user = catalog.bootstrap_admin()['user_id']
    workspace = catalog.ensure_default_workspace(user)
    barrier = Barrier(8)
    def append(batch):
        separate_connection = AccountStore(catalog.path)
        barrier.wait(timeout=10)
        return separate_connection.append_messages(user, workspace['workspace_id'], [
            {'role': 'user', 'content': f'Question {batch}'},
            {'role': 'assistant', 'content': f'Answer {batch}'},
        ], expected_namespace=workspace['storage_namespace'])
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(append, range(8))) == [2] * 8
    messages = catalog.load_messages(user, workspace['workspace_id'])
    assert len(messages) == 16
    assert {m['content'] for m in messages if m['role'] == 'user'} == {f'Question {i}' for i in range(8)}
    for question, answer in zip(messages[::2], messages[1::2]):
        assert question['role'] == 'user' and answer['role'] == 'assistant'
        assert question['content'].split()[-1] == answer['content'].split()[-1]


def test_limited_history_returns_latest_messages_in_order_without_dropping_saved_history(catalog):
    user = catalog.bootstrap_admin()['user_id']
    workspace = catalog.ensure_default_workspace(user)
    catalog.append_messages(user, workspace['workspace_id'],
                            [{'role': 'user', 'content': str(i)} for i in range(120)])
    recent = catalog.load_messages(user, workspace['workspace_id'], limit=100)
    assert [m['content'] for m in recent] == [str(i) for i in range(20, 120)]
    assert len(catalog.load_messages(user, workspace['workspace_id'])) == 120
    with pytest.raises(ValueError, match='positive integer'):
        catalog.load_messages(user, workspace['workspace_id'], limit=0)


def test_neo4j_cleanup_is_parameterized_and_scoped():
    calls = []
    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def execute_write(self, fn):
            return fn(self)
        def run(self, query, **params):
            calls.append((query, params))
            return SimpleNamespace(consume=lambda: None)
    store = Neo4jStore(graph_id='amg_private_alice', driver=SimpleNamespace(session=lambda **k: Session()))
    store._connected = True
    store.delete_all()
    assert calls == [('MATCH (n {graph_id:$graph_id}) DETACH DELETE n', {'graph_id': 'amg_private_alice'})]


def test_chroma_cleanup_deletes_only_exact_tenant_collection():
    deleted = []
    vector = VectorStore(collection_name='amg_private_alice',
                         client=SimpleNamespace(delete_collection=lambda **k: deleted.append(k)))
    vector.delete_all()
    assert deleted == [{'name': 'amg_private_alice'}]


def test_cloud_runtime_uses_catalog_namespace_for_graph_and_vector(catalog, monkeypatch):
    from chromadb.utils import embedding_functions
    from src.stores import neo4j_store, vector_store
    from src import runtime as runtime_module
    monkeypatch.setenv('LLM_FAKE', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '1')
    monkeypatch.setenv('WEB_SEARCH_PROVIDER', 'tavily')
    monkeypatch.delenv('TAVILY_API_KEY', raising=False)
    for name in ('LLM', 'QUERY', 'REASONING', 'CRITIC', 'EXTRACTION', 'GRAPH'):
        monkeypatch.setenv(f'{name}_PROVIDER', 'ollama')
    monkeypatch.setattr(runtime_module.llm_client, 'for_agent', lambda agent: SimpleNamespace())
    monkeypatch.setattr(embedding_functions, 'DefaultEmbeddingFunction', lambda: object())
    class Graph(MemoryStore):
        def __init__(self, graph_id):
            super().__init__()
            self.graph_id = graph_id
        def connect(self):
            pass
    monkeypatch.setattr(neo4j_store, 'Neo4jStore', Graph)
    monkeypatch.setattr(vector_store, 'VectorStore', lambda **kwargs: SimpleNamespace(**kwargs))
    user = catalog.bootstrap_admin()['user_id']
    workspace = catalog.ensure_default_workspace(user)
    with create_runtime(user_id=user, workspace_id=workspace['workspace_id'], account_store=catalog) as runtime:
        assert runtime.graph_store.graph_id == runtime.vector_store.collection_name == workspace['storage_namespace']
        # Runtime and private-document routes stay available without a web key;
        # configuration is validated only if the user selects web search.
        with pytest.raises(ValueError, match='TAVILY_API_KEY'):
            runtime.query.search('test')


@pytest.mark.parametrize('failure_stage', ['vector', 'final_graph_commit', 'catalog'])
def test_document_deletion_recovers_from_partial_failure(catalog, tmp_path, monkeypatch, failure_stage):
    runtime = _runtime(catalog, 'alice')
    path = tmp_path / 'atlas.txt'
    path.write_text('Atlas is managed by Alice. This is a private project document.', encoding='utf-8')
    assert runtime.ingestion.ingest_document(path)['status'] == 'ingested'
    catalog.record_document(runtime.user_id, runtime.workspace_id, 'atlas', path.name, 60)
    if failure_stage == 'vector':
        original = runtime.vector_store.delete_document
        def failure(doc_id):
            raise OSError('index offline')
        monkeypatch.setattr(runtime.vector_store, 'delete_document', failure)
        restore = lambda: monkeypatch.setattr(runtime.vector_store, 'delete_document', original)
    elif failure_stage == 'catalog':
        original = catalog.remove_document
        def failure(*args):
            raise OSError('catalog offline')
        monkeypatch.setattr(catalog, 'remove_document', failure)
        restore = lambda: monkeypatch.setattr(catalog, 'remove_document', original)
    else:
        original = runtime.graph_store.commit
        calls = []
        def failure():
            calls.append(1)
            if len(calls) == 2:
                raise OSError('commit failed')
            return original()
        monkeypatch.setattr(runtime.graph_store, 'commit', failure)
        restore = lambda: monkeypatch.setattr(runtime.graph_store, 'commit', original)
    with pytest.raises(OSError):
        runtime.delete_document('atlas')
    assert catalog.list_documents(runtime.user_id, runtime.workspace_id)
    if failure_stage != 'catalog':
        assert runtime.graph_store.documents['atlas']['status'] == 'deleting'
    restore()
    runtime.delete_document('atlas')
    assert not runtime.graph_store.notes and not runtime.graph_store.documents
    assert not runtime.vector_store.records
    assert not catalog.list_documents(runtime.user_id, runtime.workspace_id)
