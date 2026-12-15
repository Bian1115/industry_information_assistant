"""Claude 本机 PostgreSQL 验收；复用随机临时库的真实基线迁移。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select, func, event
from sqlalchemy.orm import sessionmaker
from langgraph.checkpoint.base import empty_checkpoint

from test_空库基线迁移 import migrated_database
from 阶段3测试数据 import seed_task
from core.time_utils import utc_now
from models import Task, TaskEvent, ChatMessage
from service.research_events import (ResearchEventRecorder, release_task_lease,
                                    TaskLeaseLost, TaskLeaseConflict, renew_task_lease)
from service.research_events import task_event
from service.deep_research_v2.研究流式输出 import DisplayItem
from service.任务执行器 import claim_next_task
from service.deep_research_v2.checkpoint_events import event_intent
from service.deep_research_v2.checkpointer import build_pool, LeaseFencedPostgresSaver


@pytest.fixture
def execution(migrated_database, monkeypatch):
    engine, _ = migrated_database
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr('core.database.SessionLocal', factory)
    with factory.begin() as db:
        task = seed_task(db)
        task_id, sid, uid, turn = map(str, (task.id, task.session_id, task.user_id, task.turn_id))
    lease = claim_next_task('research', '测试主机-1', lease_seconds=3600).lease
    recorder = ResearchEventRecorder(task_id=task_id, session_id=sid, user_id=uid, turn_id=turn, lease=lease)
    return engine, factory, lease, recorder, turn


def assert_sequences(factory, task_id, count):
    with factory() as db:
        task = db.get(Task, __import__('uuid').UUID(task_id))
        seqs = db.scalars(select(TaskEvent.seq).where(TaskEvent.task_id == task.id).order_by(TaskEvent.seq)).all()
        assert seqs == list(range(1, count + 1))
        assert task.next_event_seq == count


def test_twenty_writers_and_same_intent_retry(execution):
    _, factory, lease, recorder, _ = execution
    with ThreadPoolExecutor(max_workers=20) as pool:
        events = list(pool.map(lambda n: recorder.record(task_event(recorder.task_id, 1, 'item_started', content=str(n))), range(20)))
    assert sorted(e.seq for e in events) == list(range(1, 21))
    intent = str(uuid4())
    for _ in range(2):
        with factory.begin() as db:
            saved = recorder.record_in_session(db, task_event(recorder.task_id, 1, 'item_started', content='响应丢失后重试'), intent_id=intent)
            assert saved.seq == 21
    assert_sequences(factory, lease.task_id, 21)


def test_failed_insert_rolls_back_counter_and_event(execution):
    engine, factory, lease, recorder, _ = execution
    def reject(conn, cursor, statement, parameters, context, many):
        if statement.startswith('INSERT INTO task_events'):
            raise RuntimeError('注入事件写入失败')
    event.listen(engine, 'before_cursor_execute', reject)
    try:
        with pytest.raises(RuntimeError), factory.begin() as db:
            recorder.record_in_session(db, task_event(recorder.task_id, 1, 'item_started', content='不应提交'))
    finally:
        event.remove(engine, 'before_cursor_execute', reject)
    assert_sequences(factory, lease.task_id, 0)
    assert recorder.record(task_event(recorder.task_id, 1, 'item_started', content='下一次')).seq == 1


def test_expiry_takeover_and_cross_owner_are_fenced(execution):
    _, factory, lease, recorder, _ = execution
    assert claim_next_task('research', '测试主机-2') is None
    with factory.begin() as db:
        task = db.get(Task, __import__('uuid').UUID(lease.task_id))
        task.lease_until = utc_now() - timedelta(seconds=1)
    assert renew_task_lease(lease)
    with factory.begin() as db:
        db.get(Task, __import__('uuid').UUID(lease.task_id)).lease_until = utc_now() - timedelta(seconds=1)
    replacement = claim_next_task('research', '测试主机-2').lease
    assert replacement.fencing_token == lease.fencing_token + 1
    with pytest.raises(TaskLeaseLost):
        recorder.record(task_event(recorder.task_id, 1, 'item_started', content='旧请求迟到'))
    assert not release_task_lease(lease)
    assert_sequences(factory, lease.task_id, 0)


def test_checkpoint_and_progress_share_sequence_and_intent(execution):
    engine, factory, lease, recorder, _ = execution
    async def exercise():
        pool = build_pool(engine.url.set(drivername='postgresql').render_as_string(hide_password=False))
        await pool.open()
        try:
            await pool.wait()
            saver = LeaseFencedPostgresSaver(pool, lease=lease)
            cp = empty_checkpoint()
            cp['channel_values'] = {'research': {'value': 1}, 'checkpoint_events': [event_intent(DisplayItem.stage({}, recorder.task_id, 'write').event('item_completed', node='write'))]}
            cp['channel_versions'] = {'research':'1', 'checkpoint_events':'1'}
            async def checkpoint():
                return await saver.aput({'configurable':{'thread_id':lease.task_id,'checkpoint_ns':''}}, cp,
                                       {'source':'update','step':1,'parents':{}}, cp['channel_versions'])
            await asyncio.gather(checkpoint(), *[asyncio.to_thread(recorder.record, task_event(recorder.task_id, 1, 'item_started', content=str(n))) for n in range(10)])
            await checkpoint()  # 重试整个检查点，不能再分配完成事件序号。
        finally:
            await pool.close()
    asyncio.run(exercise())
    assert_sequences(factory, lease.task_id, 11)


def test_delivery_is_atomic_and_idempotent(execution, monkeypatch):
    from types import SimpleNamespace
    from service.conversation_service import ConversationService
    from service.deep_research_v2.delivery import make_commit_result
    _, factory, lease, recorder, turn = execution
    conversations = ConversationService.__new__(ConversationService)
    monkeypatch.setattr('service.conversation_service.get_conversation_service', lambda: conversations)
    commit = make_commit_result(recorder=recorder, lease=lease, task_id=lease.task_id,
        session_id=lease.session_id, user_id=lease.user_id, turn_id=turn, session_factory=factory)
    snapshot = SimpleNamespace(config={'configurable':{'checkpoint_id':'固定终态'}},
                               values={'research':{'status':'completed','final_report':'固定报告'}})
    first, again = commit(snapshot), commit(snapshot)
    assert first.intent_id == again.intent_id and first.seq == again.seq == 1
    with factory() as db:
        task = db.get(Task, __import__('uuid').UUID(lease.task_id))
        assert task.status == 'completed' and task.delivered_event_id == __import__('uuid').UUID(first.intent_id)
        messages = db.scalars(select(ChatMessage).where(ChatMessage.task_id == task.id, ChatMessage.role == 'assistant')).all()
        assert len(messages) == 1 and messages[0].content == '固定报告'
    assert_sequences(factory, lease.task_id, 1)


def test_terminal_event_failure_rolls_back_answer_and_status(execution, monkeypatch):
    from types import SimpleNamespace
    from service.conversation_service import ConversationService
    from service.deep_research_v2.delivery import make_commit_result
    engine, factory, lease, recorder, turn = execution
    monkeypatch.setattr('service.conversation_service.get_conversation_service', lambda: ConversationService.__new__(ConversationService))
    commit = make_commit_result(recorder=recorder, lease=lease, task_id=lease.task_id,
        session_id=lease.session_id, user_id=lease.user_id, turn_id=turn, session_factory=factory)
    snapshot = SimpleNamespace(config={'configurable':{'checkpoint_id':'交付失败回滚'}},
                               values={'research':{'status':'completed','final_report':'不应提前可见的报告'}})
    def reject(conn,cursor,statement,parameters,context,many):
        if statement.startswith('INSERT INTO task_events'):
            raise RuntimeError('终态事件写入故障')
    event.listen(engine,'before_cursor_execute',reject)
    try:
        with pytest.raises(RuntimeError): commit(snapshot)
    finally:
        event.remove(engine,'before_cursor_execute',reject)
    with factory() as db:
        task = db.get(Task, __import__('uuid').UUID(lease.task_id))
        assert task.status == 'running' and task.delivered_event_id is None
        assert db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.task_id == task.id, ChatMessage.role == 'assistant')) == 0
    assert_sequences(factory,lease.task_id,0)
    assert commit(snapshot).seq == 1
