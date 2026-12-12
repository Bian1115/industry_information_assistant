"""真实PG中直接删除运行任务；模型/节点受控，供应商停止耗时未评估。"""
import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from models import ChatSession, ChatMessage, Task
from models.session_purge import SessionPurge
from core.time_utils import utc_now
from service import 任务执行器 as worker
from service import session_retention_service as retention
from service.任务执行上下文 import TaskExecution, bind_execution
from 阶段5测试数据 import stage5, seed_case, assert_absent, probe_deleted_writes, timeline, snapshot, write_json


@pytest.mark.parametrize('kind', ['research', 'chat'])
def test_运行中研究直接删除后停止并拒绝写入(stage5, monkeypatch, caplog, kind):
    uid, sid, tids = seed_case(stage5, expired=False, rich=False, status='queued')
    task = worker.claim_next_task(kind, '阶段5受控执行器')
    monkeypatch.setattr(worker, 'CONTROL_SECONDS', .01)
    monkeypatch.setenv('TASK_MAX_CONCURRENT_RESEARCH', '1')
    monkeypatch.setenv('TASK_MAX_CONCURRENT_CHAT', '1')
    remaining = [task]
    def take(task_type, *args, **kw):
        return remaining.pop() if task_type == kind and remaining else None
    monkeypatch.setattr(worker, 'claim_next_task', take)
    async def exercise():
        entered, control, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        holder = []
        async def handler(task, execution):
            holder.append(execution); entered.set()
            try: await asyncio.Event().wait()
            finally: closed.set()
        original_watch = worker.TaskExecutor._watch
        async def watch(self, execution, work):
            await control.wait()
            await original_watch(self, execution, work)
        monkeypatch.setattr(worker.TaskExecutor, '_watch', watch)
        executor = worker.TaskExecutor(None, handlers={kind:handler})
        await executor.start()
        try:
            await asyncio.wait_for(entered.wait(), 3)
            execution = holder[0]
            assert len(executor._active) == 1
            timeline(stage5.output, '受控任务已运行', 类型=kind)
            from router.session_router import delete_session
            assert await delete_session(str(sid), SimpleNamespace(id=uid), object()) is None
            timeline(stage5.output, '删除接口已返回204')
            assert execution.stop_reason is None
            await probe_deleted_writes(stage5, task, execution)
            control.set()
            async def released():
                while executor._active: await asyncio.sleep(.01)
            await asyncio.wait_for(released(), 3)
            assert closed.is_set() and execution.stop_reason == 'lost'
            timeline(stage5.output, '工作退出并释放槽位')
        finally:
            control.set(); await executor.stop()
    with caplog.at_level(logging.INFO): asyncio.run(exercise())
    assert '任务已删除，正常停止' in caplog.text
    assert not [r for r in caplog.records if r.name == worker.__name__ and r.exc_info]
    assert_absent(stage5, sid, tids)
    after = snapshot(stage5.factory)
    for table in ('tasks', 'chat_messages', 'task_events', 'research_budgets', 'research_budget_attempts',
                  'research_budget_calls', 'agent_contexts', 'agent_messages', 'agent_runs'):
        assert after['各表行数'][table] == 0


def test_运行中聊天手动删除后停止(stage5, monkeypatch, caplog):
    # 显式保留清单约定的聊天用例名；参数化主体同时验证研究与聊天。
    test_运行中研究直接删除后停止并拒绝写入(stage5, monkeypatch, caplog, 'chat')


def test_过期未清理先lost仍可直接删除(stage5):
    uid, sid, tids = seed_case(stage5, expired=False, rich=False, status='queued')
    task = worker.claim_next_task('research', '阶段5过期执行器')
    execution = TaskExecution(task.lease, task.attempt)
    with stage5.factory.begin() as db: db.get(ChatSession, sid).expires_at = utc_now() - timedelta(seconds=1)
    with pytest.raises(HTTPException) as caught: asyncio.run(execution.refresh())
    assert caught.value.status_code == 404 and execution.stop_reason == 'lost'
    with stage5.factory() as db:
        row = db.get(Task, UUID(task.id))
        assert row.status == 'running' and row.cancel_requested_at is None
    assert retention.cleanup_expired_sessions().db_deleted == 1
    assert_absent(stage5, sid, tids)


def summary_service(case, sid, monkeypatch, completion):
    from service.semantic_context_service import SemanticContextService
    from service.session_summarization import SessionSummaryConfig
    from test_会话滚动摘要 import FakeTokenCounter
    with case.factory.begin() as db:
        for index in range(20):
            db.add(ChatMessage(session_id=sid, turn_id=uuid4(), role='user' if index % 2 == 0 else 'assistant',
                content=f'M{index:03d}' + 'x'*16, created_at=utc_now()+timedelta(microseconds=index)))
    service = SemanticContextService(config=SessionSummaryConfig(context_window=20000, trigger_fraction=.02, max_output_tokens=128),
                                     token_counter=FakeTokenCounter(), completion=completion)
    monkeypatch.setattr('service.semantic_context_service.get_semantic_context_service', lambda: service)
    monkeypatch.setenv('CONTEXT_COMPRESSION_ENABLED', '1')
    monkeypatch.setenv('CONTEXT_ABLATION_CONFIG', '')
    return service


def test_摘要先持会话锁则删除重试(stage5, monkeypatch):
    from service.semantic_context_service import prepare_semantic_context
    uid, sid, _ = seed_case(stage5, expired=False, rich=False)
    entered, release = threading.Event(), threading.Event()
    def model(_):
        entered.set(); assert release.wait(5); return '有效摘要'
    summary_service(stage5, sid, monkeypatch, model)
    def summarize():
        with stage5.factory() as db:
            return prepare_semantic_context(db, user_id=str(uid), session_id=str(sid))
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(summarize)
        try:
            assert entered.wait(3)
            with pytest.raises(HTTPException) as caught: retention.delete_session_with_purge(sid, uid)
            assert caught.value.status_code == 503
            with stage5.factory() as db: assert db.get(SessionPurge, sid) is None
        finally: release.set()
        assert pending.result(timeout=3).metrics['triggered']
    assert retention.delete_session_with_purge(sid, uid).db_deleted == 1


def test_删除先提交则摘要拒绝更新(stage5, monkeypatch):
    from service import semantic_context_service as summary
    uid, sid, _ = seed_case(stage5, expired=False, rich=False)
    summary_service(stage5, sid, monkeypatch, lambda _: '不应发布的摘要')
    entered, release = threading.Event(), threading.Event()
    original = summary._session_rows
    once = [True]
    def read_then_pause(*a, **kw):
        rows = original(*a, **kw)
        if once[0]:
            once[0] = False; entered.set(); assert release.wait(5)
        return rows
    monkeypatch.setattr(summary, '_session_rows', read_then_pause)
    def summarize():
        with stage5.factory() as db:
            return summary.prepare_semantic_context(db, user_id=str(uid), session_id=str(sid))
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(summarize)
        try:
            assert entered.wait(3)
            retention.delete_session_with_purge(sid, uid)
        finally: release.set()
        with pytest.raises(LookupError): pending.result(timeout=3)
    with stage5.factory() as db: assert db.get(ChatSession, sid) is None
