"""SQLite account, workspace, document and conversation catalog.

The catalog owns storage namespaces. Browser input never chooses a Neo4j graph
or Chroma collection directly. All workspace operations require an owner ID.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import uuid


def _now():
    return datetime.now(timezone.utc).isoformat()


def _password_hash(password, salt=None):
    if not isinstance(password, str) or not password or len(password) > 1024:
        raise ValueError('Password must contain 1 to 1,024 characters')
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 310_000).hex()
    return f'pbkdf2_sha256$310000${salt}${digest}'


def _password_matches(password, encoded):
    if not isinstance(password, str) or len(password) > 1024:
        return False
    try:
        algorithm, rounds, salt, expected = encoded.split('$')
        if algorithm != 'pbkdf2_sha256' or int(rounds) != 310_000:
            return False
        actual = _password_hash(password, salt).rsplit('$', 1)[1]
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


class WorkspaceAccessError(PermissionError):
    pass


class AccountStore:
    def __init__(self, path=None):
        root = Path(__file__).resolve().parents[1]
        self.path = Path(path or os.getenv('APP_ACCOUNT_DB') or root / 'data' / 'accounts.sqlite3')
        if not self.path.is_absolute():
            self.path = root / self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id),
                    name TEXT NOT NULL, storage_namespace TEXT NOT NULL UNIQUE,
                    backend TEXT NOT NULL DEFAULT 'cloud',
                    status TEXT NOT NULL DEFAULT 'active', created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS workspaces_owner ON workspaces(user_id);
                CREATE TABLE IF NOT EXISTS documents (
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    doc_id TEXT NOT NULL, source_filename TEXT NOT NULL,
                    source_bytes INTEGER NOT NULL DEFAULT 0, metadata_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL, PRIMARY KEY(workspace_id, doc_id)
                );
                CREATE TABLE IF NOT EXISTS messages (
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    position INTEGER NOT NULL, payload_json TEXT NOT NULL,
                    PRIMARY KEY(workspace_id, position)
                );
                CREATE TABLE IF NOT EXISTS workspace_traces (
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    kind TEXT NOT NULL, namespace TEXT NOT NULL, payload_json TEXT NOT NULL,
                    PRIMARY KEY(workspace_id, kind)
                );
            ''')
            columns = {row[1] for row in db.execute('PRAGMA table_info(workspaces)')}
            if 'backend' not in columns:
                db.execute("ALTER TABLE workspaces ADD COLUMN backend TEXT NOT NULL DEFAULT 'cloud'")

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA busy_timeout=15000')
        try:
            with db:
                yield db
        finally:
            db.close()

    def bootstrap_admin(self):
        """Only seed an empty catalog. Existing credentials are never reset."""
        with self._connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT user_id, username FROM users WHERE username=?', ('admin',)).fetchone()
            if row:
                return dict(row)
            if db.execute('SELECT 1 FROM users LIMIT 1').fetchone():
                return None
            user_id = uuid.uuid4().hex
            db.execute('INSERT INTO users VALUES(?,?,?,?)',
                       (user_id, 'admin', _password_hash('admin'), _now()))
            return {'user_id': user_id, 'username': 'admin'}

    def create_user(self, username, password):
        """Provisioning API; the testing UI deliberately exposes no registration."""
        if not isinstance(username, str) or not username.strip() or len(username.strip()) > 128:
            raise ValueError('Username must contain 1 to 128 characters')
        user_id = uuid.uuid4().hex
        with self._connection() as db:
            db.execute('INSERT INTO users VALUES(?,?,?,?)',
                       (user_id, username.strip(), _password_hash(password), _now()))
        return {'user_id': user_id, 'username': username.strip()}

    def authenticate(self, username, password):
        if not isinstance(username, str):
            return None
        with self._connection() as db:
            row = db.execute('SELECT * FROM users WHERE username=?', (username.strip(),)).fetchone()
        # Do the same password work for an unknown username.
        encoded = row['password_hash'] if row else 'pbkdf2_sha256$310000$' + '00' * 16 + '$' + '00' * 32
        valid = _password_matches(password, encoded)
        return {'user_id': row['user_id'], 'username': row['username']} if row and valid else None

    def set_password(self, username, password):
        """Local administrator provisioning API, called through an OS-authorized CLI."""
        encoded = _password_hash(password)
        with self._connection() as db:
            row = db.execute('SELECT user_id,username FROM users WHERE username=?', (username,)).fetchone()
            if row is None:
                raise ValueError('Unknown account')
            db.execute('UPDATE users SET password_hash=? WHERE user_id=?', (encoded, row['user_id']))
        return dict(row)

    def create_workspace(self, user_id, name='My documents', *, backend='cloud'):
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 128:
            raise ValueError('Workspace name must contain 1 to 128 characters')
        if backend not in ('cloud', 'demo'):
            raise ValueError('Backend must be cloud or demo')
        workspace_id = uuid.uuid4().hex
        with self._connection() as db:
            db.execute('INSERT INTO workspaces(workspace_id,user_id,name,storage_namespace,backend,status,created_at) '
                       'VALUES(?,?,?,?,?,?,?)',
                       (workspace_id, user_id, name.strip(), f'amg_{workspace_id}', backend, 'active', _now()))
        return self.get_workspace(user_id, workspace_id)

    def ensure_default_workspace(self, user_id, *, backend='cloud'):
        if backend not in ('cloud', 'demo'):
            raise ValueError('Backend must be cloud or demo')
        with self._connection() as db:
            # Serialize initial creation so two login tabs choose the same graph.
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM workspaces WHERE user_id=? AND backend=? ORDER BY created_at LIMIT 1',
                             (user_id, backend)).fetchone()
            if row:
                return dict(row)
            workspace_id = uuid.uuid4().hex
            db.execute('INSERT INTO workspaces(workspace_id,user_id,name,storage_namespace,backend,status,created_at) '
                       'VALUES(?,?,?,?,?,?,?)',
                       (workspace_id, user_id, 'My documents', f'amg_{workspace_id}', backend, 'active', _now()))
        return self.get_workspace(user_id, workspace_id)

    def list_workspaces(self, user_id, *, backend=None):
        with self._connection() as db:
            return [dict(r) for r in db.execute('SELECT * FROM workspaces WHERE user_id=? '
                                               'AND (? IS NULL OR backend=?) ORDER BY created_at',
                                               (user_id, backend, backend))]

    @staticmethod
    def _owned(db, user_id, workspace_id):
        row = db.execute('SELECT * FROM workspaces WHERE workspace_id=? AND user_id=?',
                         (workspace_id, user_id)).fetchone()
        if row is None:
            raise WorkspaceAccessError('Workspace is unavailable for this account')
        return dict(row)

    def get_workspace(self, user_id, workspace_id):
        with self._connection() as db:
            return self._owned(db, user_id, workspace_id)

    def load_messages(self, user_id, workspace_id, *, limit=None):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError('Message limit must be a positive integer')
        with self._connection() as db:
            self._owned(db, user_id, workspace_id)
            if limit is None:
                rows = db.execute('SELECT payload_json FROM messages WHERE workspace_id=? ORDER BY position',
                                  (workspace_id,))
            else:
                rows = db.execute('SELECT payload_json FROM ('
                                  'SELECT position,payload_json FROM messages WHERE workspace_id=? '
                                  'ORDER BY position DESC LIMIT ?) ORDER BY position', (workspace_id, limit))
            return [json.loads(r[0]) for r in rows]

    def append_messages(self, user_id, workspace_id, new_messages, *, expected_namespace=None):
        """Append a turn/batch atomically without rewriting prior conversation."""
        if not isinstance(new_messages, list) or any(not isinstance(m, dict) or m.get('role') not in
                                                   ('user', 'assistant') for m in new_messages):
            raise ValueError('Messages must be user or assistant records')
        payloads = [json.dumps(m, ensure_ascii=False) for m in new_messages]
        with self._connection() as db:
            db.execute('BEGIN IMMEDIATE')
            workspace = self._owned(db, user_id, workspace_id)
            if expected_namespace is not None and workspace['storage_namespace'] != expected_namespace:
                raise WorkspaceAccessError('Workspace changed. Reopen it before saving this conversation.')
            if workspace['status'] != 'active':
                raise WorkspaceAccessError('Workspace deletion is in progress')
            position = db.execute('SELECT COALESCE(MAX(position),-1)+1 FROM messages WHERE workspace_id=?',
                                  (workspace_id,)).fetchone()[0]
            db.executemany('INSERT INTO messages VALUES(?,?,?)',
                           [(workspace_id, position + i, payload) for i, payload in enumerate(payloads)])
        return len(payloads)

    def save_messages(self, user_id, workspace_id, messages, *, expected_namespace=None):
        if not isinstance(messages, list) or any(not isinstance(m, dict) or m.get('role') not in
                                               ('user', 'assistant') for m in messages):
            raise ValueError('Messages must be user or assistant records')
        payloads = [(workspace_id, i, json.dumps(m, ensure_ascii=False)) for i, m in enumerate(messages)]
        with self._connection() as db:
            # Hold the catalog write lock across namespace validation and the
            # update. Another tab cannot rotate storage between the two.
            db.execute('BEGIN IMMEDIATE')
            workspace = self._owned(db, user_id, workspace_id)
            if expected_namespace is not None and workspace['storage_namespace'] != expected_namespace:
                raise WorkspaceAccessError('Workspace changed. Reopen it before saving this conversation.')
            if workspace['status'] != 'active':
                raise WorkspaceAccessError('Workspace deletion is in progress')
            db.execute('DELETE FROM messages WHERE workspace_id=?', (workspace_id,))
            db.executemany('INSERT INTO messages VALUES(?,?,?)', payloads)
            if not messages:
                db.execute("DELETE FROM workspace_traces WHERE workspace_id=? AND kind='question'", (workspace_id,))

    def save_trace(self, user_id, workspace_id, kind, trace, *, expected_namespace):
        if kind not in ('ingestion', 'question') or not isinstance(trace, dict):
            raise ValueError('Invalid trace kind or data')
        payload = json.dumps(trace, ensure_ascii=False, allow_nan=False)
        if len(payload.encode('utf-8')) > 400 * 1024:
            raise ValueError('Trace exceeds the storage limit')
        with self._connection() as db:
            db.execute('BEGIN IMMEDIATE')
            workspace = self._owned(db, user_id, workspace_id)
            if workspace['storage_namespace'] != expected_namespace or workspace['status'] != 'active':
                raise WorkspaceAccessError('Workspace changed before saving diagnostics')
            db.execute('INSERT OR REPLACE INTO workspace_traces VALUES(?,?,?,?)',
                       (workspace_id, kind, expected_namespace, payload))

    def load_traces(self, user_id, workspace_id, *, expected_namespace):
        with self._connection() as db:
            workspace = self._owned(db, user_id, workspace_id)
            if workspace['storage_namespace'] != expected_namespace or workspace['status'] != 'active':
                raise WorkspaceAccessError('Workspace changed before reading diagnostics')
            rows = db.execute('SELECT kind,payload_json FROM workspace_traces WHERE workspace_id=? AND namespace=?',
                              (workspace_id, expected_namespace)).fetchall()
            return {row['kind']: json.loads(row['payload_json']) for row in rows}

    def record_document(self, user_id, workspace_id, doc_id, source_filename, source_bytes=0, metadata=None,
                        *, expected_namespace=None):
        if not isinstance(doc_id, str) or not doc_id or type(source_bytes) is not int or source_bytes < 0:
            raise ValueError('Document ID and nonnegative byte count are required')
        with self._connection() as db:
            db.execute('BEGIN IMMEDIATE')
            workspace = self._owned(db, user_id, workspace_id)
            if expected_namespace is not None and workspace['storage_namespace'] != expected_namespace:
                raise WorkspaceAccessError('Workspace changed. Reopen it before saving document metadata.')
            if workspace['status'] != 'active':
                raise WorkspaceAccessError('Workspace deletion is in progress')
            db.execute('INSERT INTO documents VALUES(?,?,?,?,?,?) ON CONFLICT(workspace_id,doc_id) '
                       'DO UPDATE SET source_filename=excluded.source_filename, source_bytes=excluded.source_bytes, '
                       'metadata_json=excluded.metadata_json, updated_at=excluded.updated_at',
                       (workspace_id, doc_id, source_filename, source_bytes,
                        json.dumps(metadata or {}, ensure_ascii=False), _now()))

    def list_documents(self, user_id, workspace_id):
        with self._connection() as db:
            self._owned(db, user_id, workspace_id)
            rows = db.execute('SELECT * FROM documents WHERE workspace_id=? ORDER BY source_filename',
                              (workspace_id,)).fetchall()
        return [dict(r) | {'metadata': json.loads(r['metadata_json'])} for r in rows]

    def usage(self, user_id, workspace_id):
        with self._connection() as db:
            self._owned(db, user_id, workspace_id)
            row = db.execute('SELECT COUNT(*) AS documents, COALESCE(SUM(source_bytes),0) AS source_bytes '
                             'FROM documents WHERE workspace_id=?', (workspace_id,)).fetchone()
        return dict(row)

    def remove_document(self, user_id, workspace_id, doc_id):
        with self._connection() as db:
            self._owned(db, user_id, workspace_id)
            db.execute('DELETE FROM documents WHERE workspace_id=? AND doc_id=?', (workspace_id, doc_id))
            # Either diagnostic may contain this file's private text/evidence.
            db.execute('DELETE FROM workspace_traces WHERE workspace_id=?', (workspace_id,))

    def mark_deleting(self, user_id, workspace_id):
        with self._connection() as db:
            self._owned(db, user_id, workspace_id)
            db.execute('UPDATE workspaces SET status=? WHERE workspace_id=?', ('deleting', workspace_id))

    def finish_deleting(self, user_id, workspace_id):
        """Retain the stable workspace, rotating storage to revoke stale sessions."""
        with self._connection() as db:
            self._owned(db, user_id, workspace_id)
            db.execute('DELETE FROM documents WHERE workspace_id=?', (workspace_id,))
            db.execute('DELETE FROM messages WHERE workspace_id=?', (workspace_id,))
            db.execute('DELETE FROM workspace_traces WHERE workspace_id=?', (workspace_id,))
            db.execute('UPDATE workspaces SET status=?, storage_namespace=? WHERE workspace_id=?',
                       ('active', f'amg_{uuid.uuid4().hex}', workspace_id))

    def remove_empty_workspace(self, user_id, workspace_id, *, expected_namespace):
        """Remove the catalog only after runtime cleanup, rejecting concurrent writes."""
        with self._connection() as db:
            db.execute('BEGIN IMMEDIATE')
            workspace = self._owned(db, user_id, workspace_id)
            if workspace['storage_namespace'] != expected_namespace or workspace['status'] != 'active':
                raise WorkspaceAccessError('Workspace changed during deletion')
            if any(db.execute(f'SELECT 1 FROM {table} WHERE workspace_id=? LIMIT 1',
                              (workspace_id,)).fetchone() for table in ('documents', 'messages')):
                raise WorkspaceAccessError('Workspace received new data; reopen before deleting')
            db.execute('DELETE FROM workspaces WHERE workspace_id=?', (workspace_id,))
