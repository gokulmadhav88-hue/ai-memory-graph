"""Persistent chat UI: python -m streamlit run app/chatbot_app.py."""
from __future__ import annotations
import logging
import os
import sqlite3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.access import enforce_access, password_login, sign_out, _clear_session
from app.pipeline_view import run_with_trace, show_trace
from src.accounts import AccountStore, WorkspaceAccessError
from src.chat import chat_answer
from src.runtime import create_runtime
from src.settings import Settings, ConfigurationError
from src.ingestion.parser import config as parser_config
from src.llm_client import LLMError
from src.stores.errors import StoreError
from app import ingestion_jobs


def _upload_progress(st, accounts, user_id, workspace):
    active = ingestion_jobs.busy()
    previous = st.session_state.get('upload_was_active', False)
    st.session_state['upload_was_active'] = active
    if previous and not active:
        # A fragment refresh alone cannot update the file count or re-enable
        # controls outside it. Finish with one full rerun after the worker ends.
        st.rerun()
    job = ingestion_jobs.snapshot(accounts, user_id, workspace)
    if not job:
        return
    st.caption(f"Upload {job['status']} · {job['elapsed_seconds']:.0f}s · {job['stage']}")
    if job['status'] == 'stopping':
        st.info('Stopping safely. An in-progress save will finish to keep memory consistent.')
    elif job['status'] == 'completed':
        st.success('Document processing completed.')
    elif job['status'] == 'stopped':
        st.info('Processing stopped. Earlier completed files are retained.')
    elif job['status'] == 'failed':
        st.error(job['error'] or 'Some files could not finish. Open Dev for details.')
    if job['trace']:
        st.session_state['ingestion_trace'] = job['trace']
    if job['reports']:
        st.session_state['last_ingestion_report'] = job['reports'][-1]


def _account_call(st, operation, *args, **kwargs):
    """Fail closed at the account-storage boundary, including disk/permission loss."""
    try:
        return operation(*args, **kwargs)
    except WorkspaceAccessError:
        raise
    except (sqlite3.Error, OSError) as exc:
        logging.getLogger(__name__).warning('Account storage unavailable (%s)', type(exc).__name__)
        _clear_session(st)
        st.error('Saved chats and account storage are temporarily unavailable. Please retry when storage is restored.')
        st.stop()


def _show_configuration_issue(st, exc, *, dev=False):
    st.info('This feature is not available yet. Ask the administrator to check its setup.')
    if dev:
        with st.expander('Configuration details'):
            st.text(str(exc))


def _retry_indexing(st, accounts, user_id, workspace, demo):
    try:
        runtime = _runtime(st, accounts, user_id, workspace, demo)
        errors = runtime.ingestion.graph_agent.flush_vector_outbox()
    except (StoreError, LLMError, ConfigurationError, OSError) as exc:
        logging.getLogger(__name__).warning('Indexing retry unavailable (%s)', type(exc).__name__)
        st.error('Could not update the search index. Reconnect the services and retry; pending work is kept.')
        return False
    if errors:
        st.error('Indexing could not finish. Check the services and retry; pending work is kept.')
        return False
    st.success('Index updated.')
    return True


def show_response(st, response, *, dev=False):
    st.markdown(response['answer_text'])
    if response.get('sources'):
        with st.expander('Sources'):
            for source in response['sources']:
                label = source.get('source_filename') or source.get('doc_id', 'Source')
                if source.get('source_type') == 'web':
                    st.link_button(label, source['url'])
                else:
                    st.write(label)
                    if source.get('page'):
                        st.caption(f"Page {source['page']}")
    if dev:
        with st.expander('Response diagnostics'):
            st.json({key: value for key, value in response.items() if key != 'answer_text'})


def _switch_workspace(st, accounts, user_id, workspace):
    key = workspace['workspace_id']
    if (st.session_state.get('loaded_workspace') != key
            or st.session_state.get('loaded_namespace') != workspace['storage_namespace']):
        for name in ('runtime', 'chat_client'):
            old = st.session_state.pop(name, None)
            if old:
                old.close()
        st.session_state['loaded_workspace'] = key
        st.session_state['loaded_namespace'] = workspace['storage_namespace']
        st.session_state['history_limit'] = 100
        for name in ('last_pipeline_trace', 'ingestion_trace', 'question_trace', 'last_ingestion_report'):
            st.session_state.pop(name, None)
        traces = _account_call(st, accounts.load_traces, user_id, key,
                              expected_namespace=workspace['storage_namespace'])
        for kind, trace in traces.items():
            st.session_state[kind + '_trace'] = trace
    st.session_state['messages'] = _account_call(st, accounts.load_messages, user_id, key,
        limit=st.session_state.get('history_limit', 100))


def _runtime(st, accounts, user_id, workspace, demo):
    engine = st.session_state.get('document_engine')
    cached = st.session_state.get('runtime')
    if cached is not None and (cached.storage_namespace != workspace['storage_namespace']
                               or st.session_state.get('runtime_engine') != engine):
        cached.close()
        st.session_state.pop('runtime', None)
    if 'runtime' not in st.session_state:
        st.session_state['runtime'] = create_runtime(demo=demo, user_id=user_id,
            workspace_id=workspace['workspace_id'], account_store=accounts, engine=engine)
        st.session_state['runtime_engine'] = engine
    return st.session_state['runtime']


def _operation(st, placeholder, kind, metadata, action, dev):
    if not dev:
        return action()
    try:
        return run_with_trace(st, placeholder, kind, metadata, action)
    finally:
        if st.session_state.get('last_pipeline_trace'):
            st.session_state[kind + '_trace'] = st.session_state['last_pipeline_trace']


def _dev_panel(st, accounts, user_id, workspace, demo):
    st.divider()
    section = st.selectbox('Inspect', ['Agent outputs', 'Stored graph', 'Documents and storage'])
    if section == 'Agent outputs':
        choices = [key for key in ('ingestion_trace', 'question_trace') if st.session_state.get(key)]
        if not choices:
            st.caption('Enable Dev, then upload a file or send a message to record outputs.')
        else:
            selected = st.selectbox('Run', choices,
                format_func=lambda key: 'Last upload' if key == 'ingestion_trace' else 'Last question')
            show_trace(st, st.session_state[selected])
        if st.session_state.get('last_ingestion_report'):
            with st.expander('Upload report'):
                st.json(st.session_state['last_ingestion_report'])
    elif section == 'Stored graph':
        if ingestion_jobs.busy():
            st.info('The graph is being updated. Agent outputs and upload progress remain available; the stored graph opens after processing finishes or stops.')
            return
        from app.graph_view import show_graph
        st.caption(f"Graph ID for this chat: {workspace['storage_namespace']}")
        st.caption('Only this chat’s memory is shown. Its files share entities; other chats have separate graph IDs.')
        try:
            runtime = _runtime(st, accounts, user_id, workspace, demo)
            with runtime.graph_store.lock:
                runtime.graph_store.refresh()
                show_graph(st, runtime.graph_store,
                           include_internal=st.checkbox('Include database bookkeeping nodes'))
        except Exception as exc:
            st.error(f'Graph unavailable ({type(exc).__name__}). Check service configuration.')
    else:
        st.caption(f"Graph ID: {workspace['storage_namespace']}")
        documents = _account_call(st, accounts.list_documents, user_id, workspace['workspace_id'])
        st.json(documents)
        if documents:
            st.caption('Deleting a document removes its graph evidence and search entries. Shared facts supported by other files remain.')
            doc_id = st.selectbox('Document', [doc['doc_id'] for doc in documents])
            if st.button('Delete selected document', disabled=ingestion_jobs.busy()):
                try:
                    runtime = _runtime(st, accounts, user_id, workspace, demo)
                    runtime.delete_document(doc_id)
                    ingestion_jobs.forget(accounts, user_id, workspace)
                    for key in ('ingestion_trace', 'question_trace', 'last_pipeline_trace', 'last_ingestion_report'):
                        st.session_state.pop(key, None)
                    st.rerun()
                except Exception as exc:
                    logging.getLogger(__name__).warning('Document deletion failed (%s)', type(exc).__name__)
                    st.error('Document deletion is incomplete. Reconnect services and retry.')
        if st.button('Retry pending indexing', disabled=ingestion_jobs.busy()):
            _retry_indexing(st, accounts, user_id, workspace, demo)


def main():
    import streamlit as st
    from dotenv import load_dotenv
    st.set_page_config(page_title='AI Memory Graph', page_icon='🧠', layout='centered')
    load_dotenv(ROOT / '.env', override=False)
    try:
        settings = Settings.from_env()
    except ConfigurationError as exc:
        logging.getLogger(__name__).warning('App configuration unavailable (%s)', type(exc).__name__)
        st.error('The app configuration is unavailable. Ask the administrator to check its settings.')
        st.stop()
    enforce_access(st, settings)
    accounts = _account_call(st, AccountStore, os.getenv('APP_ACCOUNT_DB') or ROOT / 'data' / 'accounts.sqlite3')
    identity = _account_call(st, password_login, st, accounts)
    user_id = identity['user_id']
    if st.session_state.get('app_page') == 'benchmark':
        with st.sidebar:
            st.title('Memory Graph')
            if st.button('Back to chat', use_container_width=True):
                st.session_state['app_page'] = 'chat'
                st.rerun()
            st.caption(identity['username'])
            if st.button('Sign out'):
                sign_out(st)
        from app.benchmark_view import show_benchmark
        if ingestion_jobs.busy():
            st.info('An upload is processing. Return to its chat to view progress or stop it before running a benchmark.')
            return
        show_benchmark(st, ROOT, owner_id=user_id)
        return
    demo = os.getenv('APP_DEFAULT_WORKSPACE', 'cloud').lower() == 'demo'
    backend = 'demo' if demo else 'cloud'
    default = _account_call(st, accounts.ensure_default_workspace, user_id, backend=backend)
    workspaces = _account_call(st, accounts.list_workspaces, user_id, backend=backend)
    with st.sidebar:
        st.title('Memory Graph')
        if st.button('Benchmark comparison', use_container_width=True):
            for resource in ('runtime', 'chat_client'):
                old = st.session_state.pop(resource, None)
                if old is not None:
                    old.close()
            st.session_state['app_page'] = 'benchmark'
            st.rerun()
        if st.button('New chat', use_container_width=True):
            workspace = _account_call(st, accounts.create_workspace, user_id, f'Chat {len(workspaces) + 1}', backend=backend)
            st.session_state['workspace_picker'] = workspace['workspace_id']
            st.rerun()
        options = [w['workspace_id'] for w in workspaces]
        if st.session_state.get('workspace_picker') not in options:
            st.session_state['workspace_picker'] = default['workspace_id']
        selected = st.selectbox('Saved chats', options, key='workspace_picker',
            format_func=lambda key: next(w['name'] for w in workspaces if w['workspace_id'] == key))
        workspace = _account_call(st, accounts.get_workspace, user_id, selected)
        _switch_workspace(st, accounts, user_id, workspace)
        dev = st.toggle('Dev', value=False, help='Inspect actual parser, agent and database outputs.')
        if dev:
            if 'document_engine' not in st.session_state:
                configured = os.getenv('PIPELINE_ENGINE', 'auto').strip().lower()
                st.session_state['document_engine'] = configured if configured in ('auto', 'direct', 'langgraph') else 'auto'
            st.selectbox('Document workflow', ['auto', 'direct', 'langgraph'], key='document_engine',
                         help='Auto uses Python on the CPU profile; otherwise LangGraph when installed. Chat always uses Python.')
        st.divider()
        uploads = st.file_uploader('Upload files', type=['txt', 'md', 'pdf', 'docx', 'csv', 'xlsx'],
            accept_multiple_files=True, max_upload_size=parser_config.MAX_FILE_SIZE_MB,
            key=f'uploads-{selected}')
        replace = st.checkbox('Replace existing version') if uploads else False
        upload_clicked = st.button('Read files', disabled=not uploads or ingestion_jobs.busy())
        current_job = ingestion_jobs.snapshot(accounts, user_id, workspace)
        if st.button('Stop processing', disabled=not current_job or current_job['status'] not in ('running', 'stopping')):
            ingestion_jobs.stop(accounts, user_id, workspace)
        # This fragment refreshes progress without rerunning or owning the worker.
        st.fragment(run_every='2s')(_upload_progress)(st, accounts, user_id, workspace)
    st.title('How can I help?')
    from app.benchmark_jobs import active_job
    if active_job():
        st.info('A benchmark is running. Open Benchmark comparison to view progress or pause it before chatting.')
        return
    if demo:
        st.caption('Offline demo · document answers use scripted examples.')
    trace_placeholder = st.empty()
    if upload_clicked:
        if len(uploads) > settings.max_upload_files:
            st.error(f'Upload at most {settings.max_upload_files} files at once.')
        else:
            try:
                ingestion_jobs.start(accounts, user_id, workspace,
                    [(Path(u.name.replace('\\', '/')).name, u.getvalue()) for u in uploads],
                    demo=demo, replace=replace, engine=st.session_state.get('document_engine'), dev=dev)
                st.rerun()
            except Exception as exc:
                logging.getLogger(__name__).warning('Upload failed (%s)', type(exc).__name__)
                st.error('Documents are unavailable. Check the model and database connections, then retry.')
    usage = _account_call(st, accounts.usage, user_id, selected)
    with st.sidebar:
        st.caption(f"{usage['source_bytes'] / (1024 * 1024):.2f} MB uploaded · {usage['documents']} files")
        st.caption('File size; database and index overhead excluded.')
        for doc in _account_call(st, accounts.list_documents, user_id, selected):
            st.caption(doc['source_filename'])
        with st.expander('Manage memory'):
            if st.button('Clear chat', help='Clear saved messages while keeping uploaded documents and memory.'):
                try:
                    _account_call(st, accounts.save_messages, user_id, selected, [],
                                  expected_namespace=workspace['storage_namespace'])
                    for key in ('messages', 'question_trace', 'last_pipeline_trace'):
                        st.session_state.pop(key, None)
                    st.rerun()
                except WorkspaceAccessError:
                    st.info('This memory changed in another tab. Refresh before clearing the chat.')
            confirm = st.checkbox('Delete this chat and all its document memory')
            if st.button('Delete chat', disabled=not confirm or ingestion_jobs.busy()):
                try:
                    runtime = _runtime(st, accounts, user_id, workspace, demo)
                    runtime.delete_chat()
                    runtime.close()
                    st.session_state.pop('runtime', None)
                    for key in ('messages', 'last_pipeline_trace', 'ingestion_trace', 'question_trace', 'last_ingestion_report'):
                        st.session_state.pop(key, None)
                    st.rerun()
                except Exception as exc:
                    logging.getLogger(__name__).warning('Delete failed (%s)', type(exc).__name__)
                    st.error('Deletion is incomplete. Reconnect services and retry to finish both stores.')
        st.caption(identity['username'])
        if st.button('Sign out'):
            sign_out(st)
    mode = st.radio('Answer using', ['Chat', 'Documents', 'Web search'], horizontal=True,
                    label_visibility='collapsed', key=f'answer-mode-{selected}')
    if workspace['status'] != 'active':
        st.warning('Chat deletion needs to finish. Retry Delete chat when services are connected.')
    if len(st.session_state.get('messages', [])) >= st.session_state.get('history_limit', 100):
        if st.button('Show earlier messages'):
            st.session_state['history_limit'] = st.session_state.get('history_limit', 100) + 100
            st.rerun()
    for message in st.session_state.get('messages', []):
        with st.chat_message(message['role']):
            if message.get('response'):
                show_response(st, message['response'], dev=dev)
            else:
                st.markdown(message['content'])
    if ingestion_jobs.busy():
        st.caption('Document processing is running. You can switch views; messaging resumes when it finishes or stops.')
    question = st.chat_input('Message Memory Graph', disabled=workspace['status'] != 'active' or ingestion_jobs.busy())
    if question:
        if len(question) > 2000:
            st.error('Keep questions within 2,000 characters.')
            st.stop()
        messages = st.session_state['messages']
        history = [{'role': m['role'], 'content': m['content']} for m in messages[-settings.max_history_turns:]]
        messages.append({'role': 'user', 'content': question})
        try:
            _account_call(st, accounts.append_messages, user_id, selected, [messages[-1]], expected_namespace=workspace['storage_namespace'])
        except WorkspaceAccessError:
            st.info('This memory changed in another tab. Refresh the chat before sending again.')
            st.stop()
        with st.chat_message('user'):
            st.markdown(question)
        with st.chat_message('assistant'):
            try:
                def answer():
                    if mode == 'Documents':
                        runtime = _runtime(st, accounts, user_id, workspace, demo)
                        return runtime.query.answer_question(question, history, allow_external=False)
                    if demo:
                        return {'answer_text': 'This is the offline demo. Choose Documents to test an upload. '
                                'General chat and web search need a configured live model.', 'sources': []}
                    search = None
                    if mode == 'Web search':
                        if not settings.enable_web_search:
                            raise ConfigurationError('Enable ALLOW_WEB_SEARCH and configure the search provider to use Web search.')
                        from src.web_search import configured_search
                        try:
                            search = configured_search()
                        except ValueError:
                            raise ConfigurationError('Web search needs WEB_SEARCH_PROVIDER=tavily and a private TAVILY_API_KEY.') from None
                    if 'chat_client' not in st.session_state:
                        from src.llm_client import for_agent
                        st.session_state['chat_client'] = for_agent('chat')
                    return chat_answer(question, history, llm=st.session_state['chat_client'],
                                       search=search, use_web=mode == 'Web search')
                with st.spinner('Thinking…'):
                    response = _operation(st, trace_placeholder, 'question',
                        {'mode': 'scripted_demo' if demo else 'configured_model', 'answer_mode': mode}, answer, dev)
                messages.append({'role': 'assistant', 'content': response['answer_text'], 'response': response})
                _account_call(st, accounts.append_messages, user_id, selected, [messages[-1]], expected_namespace=workspace['storage_namespace'])
                if dev and st.session_state.get('question_trace'):
                    _account_call(st, accounts.save_trace, user_id, selected, 'question',
                                  st.session_state['question_trace'], expected_namespace=workspace['storage_namespace'])
                show_response(st, response, dev=dev)
            except WorkspaceAccessError:
                st.info('This memory changed in another tab. Refresh the chat before sending again.')
            except ConfigurationError as exc:
                _show_configuration_issue(st, exc, dev=dev)
            except Exception as exc:
                logging.getLogger(__name__).warning('Question failed (%s)', type(exc).__name__)
                st.error('Could not reach the required services. Your chat is saved; please retry.')
    trace_placeholder.empty()
    if dev:
        _dev_panel(st, accounts, user_id, workspace, demo)


if __name__ == '__main__':
    main()
