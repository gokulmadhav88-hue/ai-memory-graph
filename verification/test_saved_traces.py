import pytest
from src.accounts import AccountStore, WorkspaceAccessError


def test_saved_outputs_restore_bounded_latest_per_kind_and_clean_with_memory(tmp_path):
    accounts = AccountStore(tmp_path / 'a.db')
    user = accounts.bootstrap_admin()['user_id']
    other = accounts.create_user('other', 'test')['user_id']
    workspace = accounts.ensure_default_workspace(user, backend='demo')
    wid, namespace = workspace['workspace_id'], workspace['storage_namespace']
    trace = {'events': [{'stage': 'parser', 'status': 'completed', 'payload': {'text': 'Private source'}}]}
    for kind in ('ingestion', 'question'):
        accounts.save_trace(user, wid, kind, trace, expected_namespace=namespace)
    reopened = AccountStore(accounts.path)
    assert reopened.load_traces(user, wid, expected_namespace=namespace) == {'ingestion': trace, 'question': trace}
    newer = {'events': []}
    accounts.save_trace(user, wid, 'ingestion', newer, expected_namespace=namespace)
    assert reopened.load_traces(user, wid, expected_namespace=namespace)['ingestion'] == newer
    with pytest.raises(WorkspaceAccessError):
        reopened.load_traces(other, wid, expected_namespace=namespace)
    with pytest.raises(WorkspaceAccessError):
        accounts.save_trace(user, wid, 'ingestion', trace, expected_namespace='stale')
    with pytest.raises(ValueError):
        accounts.save_trace(user, wid, 'question', {'text': 'x' * (401 * 1024)}, expected_namespace=namespace)
    accounts.save_messages(user, wid, [], expected_namespace=namespace)
    assert set(accounts.load_traces(user, wid, expected_namespace=namespace)) == {'ingestion'}
    accounts.remove_document(user, wid, 'removed')
    assert accounts.load_traces(user, wid, expected_namespace=namespace) == {}
    accounts.save_trace(user, wid, 'ingestion', trace, expected_namespace=namespace)
    accounts.mark_deleting(user, wid)
    accounts.finish_deleting(user, wid)
    fresh = accounts.get_workspace(user, wid)
    assert accounts.load_traces(user, wid, expected_namespace=fresh['storage_namespace']) == {}
