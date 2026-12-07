"""Connect parser, extractor, graph writer, and vector outbox."""
from __future__ import annotations

from pathlib import Path

from .parser import parse_document
from .parser.validator import file_hash, validate_file
from src.tracing import emit, is_tracing
from .control import checkpoint, commit_barrier, IngestionStopped


def _staged_graph_output(store, result):
    node_ids = set(result['nodes_created'])
    node_ids.update(row['into_node_id'] for row in result['nodes_merged'])
    return {'result': result, 'persistence': 'staged only; await document commit',
            'nodes': [store.nodes[nid] for nid in sorted(node_ids) if nid in store.nodes],
            'edges': [store.edges[eid] for eid in result['edges_created'] if eid in store.edges],
            'memory': store.memories.get(result.get('memory_id'))}


class IngestionPipeline:
    def __init__(self, extractor, graph_agent):
        self.extractor = extractor
        self.graph_agent = graph_agent

    def ingest_document(self, file_path, replace=False):
        path = Path(file_path)
        checkpoint()
        emit('ingestion', 'started', {'source_filename': path.name, 'replace_requested': bool(replace)})
        try:
            report = self._ingest_document(file_path, replace)
        except Exception as exc:
            emit('ingestion', 'failed', {'source_filename': path.name, 'error': str(exc)})
            raise
        status = 'failed' if report['status'] == 'failed' else (
            'skipped' if report['status'] == 'skipped_duplicate' else 'completed')
        emit('ingestion', status, report, item=path.name)
        return report

    def _ingest_document(self, file_path, replace=False):
        path = Path(file_path)
        report = {'doc_id': path.stem, 'content_hash': '', 'status': 'failed',
                  'chunks_total': 0, 'notes_informative': 0, 'notes_skipped': 0,
                  'nodes_created': 0, 'nodes_merged': 0, 'edges_created': 0,
                  'errors': [], 'vector_pending': 0, 'vector_cleanup_pending': 0, 'index_errors': []}
        store = self.graph_agent.graph_store
        try:
            digest = file_hash(validate_file(path))
            report['content_hash'] = digest
            doc_id = path.stem
            with store.lock:
                store.refresh()
                if store.document_exists(doc_id, digest) and not replace:
                    report['status'] = 'skipped_duplicate'
                    return self._outbox(report)
                replacing = self._is_replacement(store, doc_id, digest) or bool(replace and doc_id in store.documents)
                if replacing and not replace:
                    report['errors'].append('A different file with this document ID exists. Enable replace to update it.')
                    return report
            # Parsing and extraction can make slow model/network calls. Readers should
            # still be able to use the committed corpus while those calls run.
            emit('parser', 'started', {'source_filename': path.name})
            try:
                chunks = parse_document(path)
            except Exception as exc:
                emit('parser', 'failed', {'source_filename': path.name, 'error': str(exc)})
                raise
            report['chunks_total'] = len(chunks)
            if is_tracing():
                emit('parser', 'completed', lambda: {'source_filename': path.name, 'chunks_total': len(chunks),
                     'chunks': [chunk.to_dict() for chunk in chunks]})
            if not chunks:
                report['errors'].append('No readable text found. The existing document was kept.')
                return report
            if file_hash(path) != digest:
                report['errors'].append('The file changed while being parsed. Retry with a stable file.')
                return report
            notes = []
            for chunk in chunks:
                checkpoint()
                emit('extraction', 'started', {'chunk_index': chunk.chunk_index}, item=chunk.chunk_index)
                try:
                    note = self.extractor.extract_note(chunk)
                    notes.append(note)
                    emit('extraction', 'completed', note, item=chunk.chunk_index)
                except Exception as exc:
                    emit('extraction', 'failed', {'error': str(exc)}, item=chunk.chunk_index)
                    report['errors'].append(f'Chunk {chunk.chunk_index}: {exc}')
            with store.lock:
                # Another upload may have committed while extraction was running.
                store.refresh()
                if store.document_exists(doc_id, digest) and not replace:
                    report['status'] = 'skipped_duplicate'
                    return self._outbox(report)
                replacing = self._is_replacement(store, doc_id, digest) or bool(replace and doc_id in store.documents)
                if replacing and not replace:
                    report['errors'].append('A different file with this document ID exists. Enable replace to update it.')
                    return report
                if replacing and report['errors']:
                    return self._outbox(report)
                if replacing and not any(note.is_informative for note in notes):
                    report['errors'].append('Replacement produced no informative notes. The existing document was kept.')
                    return self._outbox(report)
                before = store.snapshot()
                old_ids = list(store.documents.get(doc_id, {}).get('vector_delete_note_ids', []))
                if replacing:
                    old_ids.extend(nid for nid, n in store.notes.items() if n['doc_id'] == doc_id)
                    store.delete_document(doc_id)
                try:
                    for note in notes:
                        checkpoint()
                        emit('graph', 'started', {'note_id': note.note_id,
                             'persistence': 'not committed; integrating document staging state'}, item=note.note_id)
                        try:
                            result = self.graph_agent.ingest_note(note, defer_commit=True)
                            if is_tracing():
                                emit('graph', 'skipped' if result['skipped'] else 'completed',
                                     lambda: _staged_graph_output(store, result), item=note.note_id)
                            report['notes_informative'] += int(note.is_informative)
                            report['notes_skipped'] += int(result['skipped'])
                            for key in ('nodes_created', 'nodes_merged', 'edges_created'):
                                report[key] += len(result[key])
                        except Exception as exc:
                            emit('graph', 'failed', {'error': str(exc),
                                 'persistence': 'failed note integration restored its staging snapshot'},
                                 item=note.note_id)
                            report['errors'].append(f'Chunk {note.chunk_index}: {exc}')
                            if replacing:
                                raise
                    report['status'] = 'failed' if report['errors'] else ('replaced' if replacing else 'ingested')
                    store.documents[doc_id] = {'content_hash': digest,
                                               'status': 'partial' if report['errors'] else 'complete'}
                    if old_ids and self.graph_agent.vector_store is not None:
                        store.documents[doc_id]['vector_delete_note_ids'] = list(dict.fromkeys(old_ids))
                    emit('storage', 'started', {'operation': 'commit_document_graph', 'doc_id': doc_id,
                         'persistence': 'commit not yet confirmed'})
                    commit_barrier()
                    store.commit()
                    emit('storage', 'completed', {'operation': 'commit_document_graph', 'doc_id': doc_id,
                         'persistence': 'graph store commit returned successfully',
                         'document': store.documents[doc_id], 'partial': bool(report['errors']),
                         'notes_informative': report['notes_informative'],
                         'nodes_created': report['nodes_created'], 'edges_created': report['edges_created']})
                except (Exception, IngestionStopped) as exc:
                    store.restore(before)
                    emit('storage', 'failed', {'operation': 'commit_document_graph', 'doc_id': doc_id,
                         'error': str(exc), 'staging_snapshot_restored': True,
                         'persistence': 'staged document changes discarded; durable commit not confirmed'})
                    for key in ('nodes_created', 'nodes_merged', 'edges_created'):
                        report[key] = 0
                    raise
                return self._outbox(report)
        except Exception as exc:
            report['status'] = 'failed'
            report['errors'].append(str(exc))
            return report

    @staticmethod
    def _is_replacement(store, doc_id, digest):
        return (any(n['doc_id'] == doc_id and n['content_hash'] != digest for n in store.notes.values())
                or bool(store.documents.get(doc_id) and store.documents[doc_id]['content_hash'] != digest))

    def _outbox(self, report):
        emit('indexing', 'started', {'operation': 'flush_vector_outbox', 'scope': 'workspace-wide'})
        try:
            report['index_errors'].extend(self.graph_agent.flush_vector_outbox())
        except Exception as exc:
            emit('indexing', 'failed', {'operation': 'flush_vector_outbox', 'error': str(exc),
                 'graph_commit': 'see storage event; an indexing failure does not undo a successful graph commit'})
            raise
        report['vector_pending'] = sum(bool(n.get('vector_pending'))
                                      for n in self.graph_agent.graph_store.notes.values())
        report['vector_cleanup_pending'] = sum(bool(d.get('vector_delete_note_ids'))
                                              for d in self.graph_agent.graph_store.documents.values()) + sum(
                                                  bool(n.get('vector_delete_pending'))
                                                  for n in self.graph_agent.graph_store.notes.values())
        emit('indexing', 'failed' if report['index_errors'] else 'completed',
             {'operation': 'flush_vector_outbox', 'scope': 'workspace-wide',
              'index_errors': report['index_errors'], 'vector_pending': report['vector_pending'],
              'vector_cleanup_pending': report['vector_cleanup_pending'],
              'up_to_date': not (report['vector_pending'] or report['vector_cleanup_pending'] or report['index_errors'])})
        return report


def ingest_document(file_path, replace=False, *, pipeline=None):
    if pipeline is None:
        from src.runtime import create_runtime
        with create_runtime() as runtime:
            return runtime.ingestion.ingest_document(file_path, replace)
    return pipeline.ingest_document(file_path, replace)
