"""仅 Claude 本机运行：真实 PostgreSQL + HTTP 入口；图/模型用确定性替身。"""
import asyncio
import json
from types import SimpleNamespace
from uuid import UUID, uuid4
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import select, func
from sqlalchemy.orm import sessionmaker

from test_空库基线迁移 import migrated_database
from models import User, ChatSession, Task, TaskEvent, ChatMessage
from service.conversation_service import ConversationService
from service.research_events import ResearchEventRecorder
from service.deep_research_v2.checkpointer import build_pool, LeaseFencedPostgresSaver
from service.deep_research_v2.delivery import make_commit_result
import importlib

# router 包把 research_router 重新导出为 APIRouter 对象，必须按模块路径取模块本身。
routes = importlib.import_module("router.research_router")


@pytest.fixture
def endpoint(migrated_database, monkeypatch):
    engine, _ = migrated_database
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    uid, sid = uuid4(), uuid4()
    with factory.begin() as db:
        db.add(User(id=uid, username=str(uid), email=f'{uid}@example.invalid', hashed_password='test'))
        db.flush()
        db.add(ChatSession(id=sid, user_id=uid))
    monkeypatch.setattr('core.database.SessionLocal', factory)
    conversation = ConversationService.__new__(ConversationService)
    conversation.session_memory = Mock()  # 本用例验证 PostgreSQL；派生 Redis 缓存使用替身。
    monkeypatch.setattr(routes, 'get_conversation_service', lambda: conversation)
    monkeypatch.setattr('service.conversation_service.get_conversation_service', lambda: conversation)
    context = Mock()
    context.build.return_value = {'session_task': {'status': 'research'}}
    monkeypatch.setattr(routes, 'get_research_context_service', lambda: context)
    app = FastAPI()
    app.include_router(routes.router)
    def database():
        with factory() as db:
            yield db
    app.dependency_overrides[routes.get_db] = database
    app.dependency_overrides[routes.get_current_user_required] = lambda: SimpleNamespace(id=uid)
    return app, engine, factory, uid, sid, context


def test_clarification_creates_no_task(endpoint, monkeypatch):
    app, _, factory, uid, sid, context = endpoint
    context.build.return_value = {'session_task': {'status':'clarify', 'clarification_question':'请明确范围'}}
    monkeypatch.setattr(routes, 'get_research_service', lambda request: SimpleNamespace(resolve_allowed_domains=lambda value: []))
    turn = uuid4()
    async def request():
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            response = await client.post('/research/stream', json={'session_id':str(sid), 'turn_id':str(turn), 'query':'问题'})
            assert response.status_code == 200 and 'session_clarification' in response.text
    asyncio.run(request())
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(Task).where(Task.session_id == sid)) == 0
        messages = db.scalars(select(ChatMessage).where(ChatMessage.session_id == sid)).all()
        assert len(messages) == 2 and all(m.task_id is None for m in messages)


def test_interruption_resume_token_and_terminal_delivery(endpoint, monkeypatch):
    app, engine, factory, uid, sid, _ = endpoint
    turn = uuid4()
    tokens, task_ids = [], []
    async def exercise():
        pool = build_pool(engine.url.set(drivername='postgresql').render_as_string(hide_password=False))
        await pool.open()
        try:
            await pool.wait()
            class Research:
                def resolve_allowed_domains(self, value): return []
                async def read_state(self, task_id):
                    # 路由恢复条件取真实检查点是否存在；图节点行为用确定性替身。
                    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                    cp = await AsyncPostgresSaver(pool).aget_tuple({'configurable':{'thread_id':task_id}})
                    return {'exists':cp is not None, 'resumable':True, 'delivery_ready':False, 'status':'running'}
                async def research(self, **kwargs):
                    lease = kwargs['lease']
                    tokens.append(lease.fencing_token); task_ids.append(lease.task_id)
                    recorder = ResearchEventRecorder(task_id=lease.task_id, session_id=str(sid), user_id=str(uid), lease=lease)
                    cp = empty_checkpoint()
                    cp['channel_values'] = {'research': {'status':'running'}}
                    cp['channel_versions'] = {'research':'1'}
                    config = await LeaseFencedPostgresSaver(pool, lease=lease).aput(
                        {'configurable':{'thread_id':lease.task_id,'checkpoint_ns':''}}, cp,
                        {'source':'update','step':1,'parents':{}}, cp['channel_versions'])
                    if not kwargs.get('resume'):
                        event = recorder.record({'type':'research_interrupted','content':'模拟浏览器断开'})
                    else:
                        snapshot = SimpleNamespace(config=config, values={'research':{'status':'completed','final_report':'入口验收报告'}})
                        event = make_commit_result(recorder=recorder, lease=lease, task_id=lease.task_id,
                            session_id=str(sid), user_id=str(uid), turn_id=str(turn), session_factory=factory)(snapshot)
                    yield 'data: '+json.dumps(event.to_wire(), ensure_ascii=False)+'\n\n'
            monkeypatch.setattr(routes, 'get_research_service', lambda request: Research())
            async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
                first = await client.post('/research/stream', json={'session_id':str(sid),'turn_id':str(turn),'query':'问题'})
                assert first.status_code == 200, first.text
                with factory() as db:
                    task = db.get(Task, UUID(task_ids[0]))
                    assert task.id != turn and task.status == 'running' and task.owner_id is None
                resumed = await client.post('/research/resume/'+task_ids[0])
                assert resumed.status_code == 200 and 'task_completed' in resumed.text, resumed.text
                events = await client.get('/research/runs/'+task_ids[0]+'/events')
                assert [e['seq'] for e in events.json()['events']] == [1,2]
            assert task_ids[0] == task_ids[1] and tokens == [1,2]
            with factory() as db:
                task = db.get(Task, UUID(task_ids[0]))
                assert task.status == 'completed'
                answer = db.scalar(select(ChatMessage).where(ChatMessage.task_id == task.id, ChatMessage.role == 'assistant'))
                assert answer.content == '入口验收报告' and answer.turn_id == turn
        finally:
            await pool.close()
    asyncio.run(exercise())
