"""提交/取消入口：离线参数与预处理，真实 PG 唯一约束和权限。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock
from uuid import uuid4, UUID
import pytest
from sqlalchemy import select, func
from sqlalchemy.orm import sessionmaker
from pydantic import ValidationError
from test_空库基线迁移 import migrated_database
from models import User, ChatSession, ChatMessage, Task
from service import 任务提交服务 as submit
from service.conversation_service import ConversationService


@pytest.fixture
def submission(migrated_database, monkeypatch):
    engine, _ = migrated_database
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    uid, sid = uuid4(), uuid4()
    with factory.begin() as db:
        db.add(User(id=uid, username=str(uid), email=f'{uid}@example.invalid', hashed_password='test'))
        db.flush()
        db.add(ChatSession(id=sid, user_id=uid))
    monkeypatch.setattr('core.database.SessionLocal', factory)
    conversation = ConversationService.__new__(ConversationService)
    conversation.session_memory = Mock()
    conversation.get_prompt_history = Mock(return_value=[{'role':'user','content':'来自授权历史'}])
    monkeypatch.setattr(submit, 'get_conversation_service', lambda: conversation)
    monkeypatch.setattr('service.conversation_service.get_conversation_service', lambda: conversation)
    context = Mock(build=Mock(return_value={'session_task': {'status':'research'}}))
    monkeypatch.setattr('service.research_context_service.get_research_context_service', lambda: context)
    return factory, uid, sid, context


def test_same_turn_serial_and_concurrent(submission):
    factory, uid, sid, _ = submission
    for concurrent in (False, True):
        turn = uuid4()
        def call(_):
            return asyncio.run(submit.submit_task(uid, sid, turn, 'chat', {'question':'固定问题'}))
        if concurrent:
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(call, range(3)))
        else:
            results = [call(i) for i in range(3)]
        assert len({r['task_id'] for r in results}) == 1
        with factory() as db:
            tasks = db.scalars(select(Task).where(Task.session_id==sid, Task.turn_id==turn)).all()
            assert len(tasks) == 1 and tasks[0].status == 'queued' and tasks[0].attempt == 0
            assert tasks[0].input_payload['history'][0]['content'] == '来自授权历史'
            assert db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.session_id==sid, ChatMessage.turn_id==turn)) == 1


def test_clarification_no_task(submission):
    factory, uid, sid, context = submission
    context.build.return_value = {'session_task': {'status':'clarify', 'clarification_question':'请明确范围'}}
    turn = uuid4()
    first = asyncio.run(submit.submit_task(uid,sid,turn,'research',{'query':'第二个'}))
    again = asyncio.run(submit.submit_task(uid,sid,turn,'research',{'query':'第二个'}))
    assert first == again and first['kind'] == 'clarification'
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Task).where(Task.session_id==sid)) == 0
        messages=db.scalars(select(ChatMessage).where(ChatMessage.session_id==sid)).all()
        assert len(messages)==2 and all(m.task_id is None for m in messages)
    assert context.build.call_count == 1


def test_cancel_idempotent_and_foreign_access_denied(submission):
    from fastapi import HTTPException
    factory, uid, sid, _ = submission
    task = asyncio.run(submit.submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    ident = task['task_id']
    for call in (submit.read_task, submit.read_events, submit.request_task_cancel):
        with pytest.raises(HTTPException): call(uuid4(), sid, ident)
    submit.request_task_cancel(uid,sid,ident)
    with factory() as db: first=db.get(Task,UUID(ident)).cancel_requested_at
    submit.request_task_cancel(uid,sid,ident)
    with factory.begin() as db:
        row=db.get(Task,UUID(ident)); assert row.cancel_requested_at==first
        row.status='completed'
    assert submit.request_task_cancel(uid,sid,ident)['status']=='completed'


def test_request_rejects_model_snapshot_and_forged_history():
    for extra in ({'model_config_snapshot':{}}, {'history':[]}):
        with pytest.raises(ValidationError):
            submit.ChatRequest(session_id=uuid4(),turn_id=uuid4(),question='问题',**extra)
    assert submit.ResearchRequest(session_id=uuid4(),turn_id=uuid4(),query='问题',critic_enabled=False).critic_enabled is False


def test_existing_task_does_not_repeat_preprocessing(monkeypatch):
    monkeypatch.setattr(submit,'_existing',lambda *args:{'task_id':'已有任务','status':'completed'})
    prepare=Mock(side_effect=AssertionError('不得重做预处理'))
    monkeypatch.setattr(submit,'_prepare',prepare)
    result=asyncio.run(submit.submit_task('u','s','t','chat',{'question':'新参数'}))
    assert result['status']=='completed'; prepare.assert_not_called()


def test_summary_failure_blocks_task_creation(monkeypatch):
    from service.semantic_context_service import SemanticContextError
    monkeypatch.setattr(submit,'_existing',lambda *args:None)
    monkeypatch.setattr(submit,'_prepare',lambda *args:None)
    monkeypatch.setattr('service.research_context_service.get_research_context_service',
        lambda:SimpleNamespace(build=Mock(side_effect=SemanticContextError('摘要失败'))))
    save=Mock(); monkeypatch.setattr(submit,'_save_submission',save)
    with pytest.raises(SemanticContextError):
        asyncio.run(submit.submit_task(uuid4(),uuid4(),uuid4(),'research',{'query':'问题'}))
    save.assert_not_called()


def test_research_options_saved_without_model_config(monkeypatch):
    monkeypatch.setattr(submit,'_existing',lambda *args:None)
    monkeypatch.setattr(submit,'_prepare',lambda *args:None)
    monkeypatch.setattr('service.research_context_service.get_research_context_service',lambda:SimpleNamespace(build=lambda **k:{}))
    monkeypatch.setattr(submit,'_save_submission',lambda u,r,t,p:p)
    payload=asyncio.run(submit.submit_task(uuid4(),uuid4(),uuid4(),'research',{'query':'问题',
        'critic_enabled':False,'citation_verification':{'report_claims':True},
        'agent_compression':{'LeadWriter':{'semantic_summary':False}}}))
    assert payload['critic_enabled'] is False and payload['citation_verification']['report_claims'] is True
    assert 'model' not in payload and 'api_key' not in payload
