import sys
from types import SimpleNamespace
import pytest
from tools import workspace_storage


def test_reset_rejects_mismatched_workspace_before_connecting(monkeypatch):
    monkeypatch.setenv('NEO4J_GRAPH_ID', 'private_a')
    monkeypatch.setenv('CHROMA_COLLECTION', 'private_b')
    monkeypatch.setattr(sys, 'argv', ['workspace_storage.py', 'reset', '--workspace', 'private_a'])
    with pytest.raises(SystemExit, match='No changes made'):
        workspace_storage.main()


def test_reset_targets_only_named_scope_and_collection(monkeypatch, capsys):
    for key, value in {'NEO4J_GRAPH_ID': 'test_scope', 'CHROMA_COLLECTION': 'test_scope',
            'CHROMA_PATH': '/app/data/chroma', 'NEO4J_URI': 'neo4j+s://example.org',
            'NEO4J_USERNAME': 'test', 'NEO4J_PASSWORD': 'private-test-secret',
            'NEO4J_DATABASE': 'test'}.items():
        monkeypatch.setenv(key, value)
    calls, collections = [], []
    class NotFound(Exception):
        pass
    class Result:
        def consume(self):
            return None
        def data(self):
            return []
    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def execute_write(self, fn):
            return fn(self)
        def execute_read(self, fn):
            return fn(self)
        def run(self, query, **params):
            calls.append((query, params))
            return Result()
    class Driver:
        def verify_connectivity(self):
            pass
        def session(self, **kw):
            return Session()
        def close(self):
            pass
    class Client:
        def delete_collection(self, name):
            collections.append(name)
        def get_collection(self, *a, **k):
            raise NotFound()
    monkeypatch.setitem(sys.modules, 'neo4j', SimpleNamespace(GraphDatabase=SimpleNamespace(driver=lambda *a, **k: Driver())))
    monkeypatch.setitem(sys.modules, 'chromadb', SimpleNamespace(PersistentClient=lambda **k: Client(),
                                                              errors=SimpleNamespace(NotFoundError=NotFound)))
    monkeypatch.setattr(sys, 'argv', ['workspace_storage.py', 'reset', '--workspace', 'test_scope'])
    workspace_storage.main()
    assert collections == ['test_scope']
    deletes = [(q, p) for q, p in calls if 'DELETE' in q]
    assert len(deletes) == 1 and 'graph_id:$scope' in deletes[0][0]
    assert deletes[0][1]['scope'] == 'test_scope'
    assert 'private-test-secret' not in capsys.readouterr().out
