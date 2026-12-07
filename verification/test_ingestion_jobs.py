from threading import Event
from time import monotonic, sleep
import pytest

from app import ingestion_jobs as jobs
from src.accounts import AccountStore, WorkspaceAccessError
from src.ingestion.control import ingestion_control, checkpoint, commit_barrier, IngestionStopped
from src.runtime import create_runtime


def wait_job(accounts, user, workspace):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        state = jobs.snapshot(accounts, user, workspace)
        if state['status'] not in ('running', 'stopping'):
            return state
        sleep(.01)
    pytest.fail('Job did not terminate')


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv('APP_ENV', 'local')
    monkeypatch.setenv('APP_AUTH_REQUIRED', '0')
    monkeypatch.setenv('ALLOW_WEB_SEARCH', '0')
    monkeypatch.setenv('PIPELINE_ENGINE', 'direct')
    accounts = AccountStore(tmp_path / 'a.db')
    user = accounts.bootstrap_admin()['user_id']
    workspace = accounts.ensure_default_workspace(user, backend='demo')
    return accounts, user, workspace


def test_job_survives_unrelated_session_runtime_close_and_is_owned(setup):
    accounts, user, workspace = setup
    session_runtime = create_runtime(demo=True, account_store=accounts, user_id=user,
                                     workspace_id=workspace['workspace_id'])
    jobs.start(accounts, user, workspace, [('one.txt', b'Atlas is managed by Alice. This is a private project document.')], demo=True, dev=True)
    session_runtime.close()
    state = wait_job(accounts, user, workspace)
    assert state['status'] == 'completed'
    assert state['trace']['events']
    assert accounts.usage(user, workspace['workspace_id'])['documents'] == 1
    stranger = accounts.create_user('other', 'test')['user_id']
    with pytest.raises(WorkspaceAccessError):
        jobs.stop(accounts, stranger, workspace)


def test_cancel_during_graph_rolls_back_and_duplicate_click_rejected(setup, monkeypatch):
    accounts, user, workspace = setup
    from src.ingestion.graph_agent import GraphAgent
    entered, release = Event(), Event()
    original = GraphAgent._resolve
    def blocked(self, entity, note_id):
        result = original(self, entity, note_id)
        entered.set()
        assert release.wait(3)
        checkpoint()
        return result
    monkeypatch.setattr(GraphAgent, '_resolve', blocked)
    files = [('one.txt', b'Atlas is managed by Alice. This is a private project document.')]
    jobs.start(accounts, user, workspace, files, demo=True)
    try:
        assert entered.wait(3)
        with pytest.raises(ValueError, match='already'):
            jobs.start(accounts, user, workspace, files, demo=True)
        jobs.stop(accounts, user, workspace)
    finally:
        release.set()
    assert wait_job(accounts, user, workspace)['status'] == 'stopped'
    with create_runtime(demo=True, account_store=accounts, user_id=user,
                        workspace_id=workspace['workspace_id']) as runtime:
        assert not runtime.graph_store.nodes and not runtime.graph_store.notes
        assert not runtime.graph_store.documents and not runtime.vector_store.records
    assert accounts.usage(user, workspace['workspace_id'])['documents'] == 0
    monkeypatch.setattr(GraphAgent, '_resolve', original)
    jobs.start(accounts, user, workspace, files, demo=True)
    assert wait_job(accounts, user, workspace)['status'] == 'completed'


def test_cancel_before_work_and_commit_barrier():
    stop = Event()
    with ingestion_control(stop):
        stop.set()
        with pytest.raises(IngestionStopped):
            checkpoint()
    stop.clear()
    with ingestion_control(stop):
        commit_barrier()
        stop.set()
        checkpoint()  # A save in progress finishes its outbox protocol.


def test_late_stop_finishes_graph_index_and_catalog_consistently(setup, monkeypatch):
    accounts, user, workspace = setup
    from src.ingestion.graph_agent import MemoryStore
    original = MemoryStore.commit
    def commit_then_stop(self):
        result = original(self)
        jobs.stop(accounts, user, workspace)
        return result
    monkeypatch.setattr(MemoryStore, 'commit', commit_then_stop)
    jobs.start(accounts, user, workspace, [('one.txt', b'Atlas is managed by Alice. This is a private project document.')], demo=True)
    assert wait_job(accounts, user, workspace)['status'] == 'completed'
    assert accounts.usage(user, workspace['workspace_id'])['documents'] == 1
    with create_runtime(demo=True, account_store=accounts, user_id=user,
                        workspace_id=workspace['workspace_id']) as runtime:
        assert runtime.graph_store.documents and runtime.vector_store.records
        assert not any(n.get('vector_pending') for n in runtime.graph_store.notes.values())


@pytest.mark.parametrize('name,content', [('../x.txt', b'x'), ('empty.txt', b''), ('x.exe', b'x'), ('CON.txt', b'x')])
def test_invalid_uploads_never_start_worker(setup, name, content):
    with pytest.raises(ValueError):
        jobs.start(*setup, [(name, content)], demo=True)


def test_distinct_facts_skip_memory_proposal_without_losing_edges(setup, tmp_path, monkeypatch):
    accounts, user, workspace = setup
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    with create_runtime(demo=True, account_store=accounts, user_id=user,
                        workspace_id=workspace['workspace_id']) as runtime:
        calls = []
        original = runtime.clients['graph'].complete_json
        def observe(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)
        monkeypatch.setattr(runtime.clients['graph'], 'complete_json', observe)
        for project in ('Atlas', 'Beacon'):
            path = tmp_path / (project + '.txt')
            path.write_text(f'{project} is managed by Alice. This is a private project document.')
            assert runtime.ingestion.ingest_document(path)['status'] == 'ingested'
        assert calls == []
        assert len(runtime.graph_store.edges) == 2
        assert len(runtime.graph_store.notes) == 2
        assert len(runtime.vector_store.records) == 2
        assert {n['name'] for n in runtime.graph_store.nodes.values()} == {'Atlas', 'Beacon', 'Alice'}


def test_generic_suffix_alone_does_not_trigger_identity_call(monkeypatch):
    from src.ingestion.graph_agent import GraphAgent, MemoryStore
    monkeypatch.setenv('QUERY_PROFILE', 'cpu')
    class FailModel:
        def complete_json(self, *args, **kwargs):
            pytest.fail('Generic shared suffix must not cause a model request')
    graph = GraphAgent(MemoryStore(), llm=FailModel())
    first, _ = graph._resolve({'name': 'Data Lab', 'type': 'Organization'}, 'one')
    second, _ = graph._resolve({'name': 'Systems Lab', 'type': 'Organization'}, 'two')
    assert first != second


def test_extraction_has_one_repair_layer_and_does_not_retry_transport(monkeypatch):
    from src.llm_client import LLMClient, LLMError
    from src.ingestion.extraction_agent import ExtractionAgent, ExtractionError
    client = LLMClient(provider='fake', agent='extraction')
    calls = []
    def malformed(*args, **kwargs):
        calls.append(1)
        return 'invalid json'
    monkeypatch.setattr(client, '_raw', malformed)
    data = {'doc_id': 'one', 'chunk_index': 0, 'text': 'Atlas is managed by Alice.'}
    with pytest.raises(ExtractionError):
        ExtractionAgent(client).extract_note(data)
    assert len(calls) == 2
    calls.clear()
    def disconnected(*args, **kwargs):
        calls.append(1)
        raise LLMError('service unavailable')
    monkeypatch.setattr(client, '_raw', disconnected)
    with pytest.raises(LLMError):
        ExtractionAgent(client).extract_note(data)
    assert len(calls) == 1


def test_definition_answer_is_concise_and_document_deletion_keeps_other_chat(setup, tmp_path):
    accounts, user, workspace = setup
    another = accounts.create_workspace(user, 'Separate graph', backend='demo')
    assert another['storage_namespace'] != workspace['storage_namespace']
    runtimes = [create_runtime(demo=True, account_store=accounts, user_id=user,
                              workspace_id=w['workspace_id']) for w in (workspace, another)]
    source = tmp_path / 'atlas.txt'
    source.write_text('Atlas is managed by Maya. Atlas is a document search project. The team coordinates integration work.')
    try:
        for runtime in runtimes:
            assert runtime.ingestion.ingest_document(source)['status'] == 'ingested'
        answer = runtimes[0].query.answer_question('Who is Atlas?')['answer_text']
        assert 'Atlas is a document search project.' in answer
        assert 'coordinates' not in answer and len(answer) < 100
        runtimes[0].delete_document('atlas')
        assert not runtimes[0].graph_store.nodes and not runtimes[0].graph_store.edges
        assert not runtimes[0].vector_store.records
        assert runtimes[1].graph_store.nodes and runtimes[1].vector_store.records
    finally:
        for runtime in runtimes:
            runtime.close()


def test_delete_chat_removes_catalog_graph_and_vectors_only_for_that_chat(setup, tmp_path):
    accounts, user, first = setup
    second = accounts.create_workspace(user, 'Keep', backend='demo')
    source = tmp_path / 'file.txt'
    source.write_text('Atlas is managed by Maya. This is a private project document.')
    runtimes = [create_runtime(demo=True, account_store=accounts, user_id=user,
                              workspace_id=w['workspace_id']) for w in (first, second)]
    try:
        for runtime in runtimes:
            report = runtime.ingestion.ingest_document(source)
            assert report['status'] == 'ingested'
            accounts.record_document(user, runtime.workspace_id, source.stem, source.name, 80)
            accounts.append_messages(user, runtime.workspace_id, [{'role': 'user', 'content': 'Hello'}])
        runtimes[0].delete_chat()
        assert not runtimes[0].graph_store.nodes and not runtimes[0].vector_store.records
        with pytest.raises(WorkspaceAccessError):
            accounts.get_workspace(user, first['workspace_id'])
        assert accounts.load_messages(user, second['workspace_id'])
        assert runtimes[1].graph_store.nodes and runtimes[1].vector_store.records
    finally:
        for runtime in runtimes:
            runtime.close()
