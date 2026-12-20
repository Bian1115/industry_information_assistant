"""阶段5真实迁移隔离库、受控存储替身和中文验收产物；不接触日常数据库/Redis。"""
import asyncio
import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select, text, func
from sqlalchemy.orm import sessionmaker
from core.time_utils import utc_now
from models import (User, ChatSession, Task, TaskEvent, ResearchBudget, ResearchBudgetAttempt,
                    ResearchBudgetCall, AgentContext, AgentMessage, AgentRun, KnowledgeBase, Document, IndustryStats, CompanyData, PolicyData)
from service import session_retention_service as retention
from service.session_memory_service import RedisSessionMemoryService
from service.deep_research_v2.outline_evidence import snapshot_root, safe_component
from test_空库基线迁移 import create_migrated_database
from test_session_memory import FakeRedis, FakeTokenCounter
from 阶段3测试数据 import seed_task


def output_directory(name, tmp_path):
    root = Path(os.getenv('STAGE5_ACCEPTANCE_OUTPUT_DIR', str(tmp_path / '阶段5验收')))
    path = root / (name + '-' + uuid4().hex[:8])
    path.mkdir(parents=True)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


def timeline(output, event, **data):
    with (output / '删除与停止时间线.jsonl').open('a') as stream:
        stream.write(json.dumps({'时间': utc_now().isoformat(), '事件': event, **data}, ensure_ascii=False, default=str) + '\n')


def snapshot(factory, memory=None):
    with factory() as db:
        names = db.scalars(text("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename")).all()
        counts = {name: db.scalar(text('SELECT count(*) FROM "' + name + '"')) for name in names}
        purges = [dict(row) for row in db.execute(text('SELECT * FROM session_purges')).mappings()]
        tasks = [dict(row) for row in db.execute(text('SELECT id,status,attempt,cancel_requested_at FROM tasks')).mappings()]
    return {'各表行数': counts, '清单': purges, '任务': tasks,
            '档案文件': sorted(str(p.relative_to(snapshot_root())) for p in snapshot_root().rglob('*') if p.is_file()),
            'Redis替身键': sorted(memory.redis.values) if memory else []}


@pytest.fixture
def stage5(request, monkeypatch, tmp_path):
    if os.getenv('STAGE3_POSTGRES') != '1':
        pytest.skip('待 Claude 本机验收：须 STAGE3_POSTGRES=1 和隔离库管理连接')
    output = output_directory(request.node.name, tmp_path)
    generator = create_migrated_database()
    engine, _ = next(generator)
    factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    monkeypatch.setattr(retention, 'SessionLocal', factory)
    monkeypatch.setattr('core.database.SessionLocal', factory)
    monkeypatch.setenv('RESEARCH_SNAPSHOT_DIR', str(output / '研究原文档案'))
    memory = RedisSessionMemoryService(redis_client=FakeRedis(), token_counter=FakeTokenCounter(), enabled=True)
    monkeypatch.setattr('service.session_memory_service.get_session_memory_service', lambda: memory)
    url = engine.url.set(drivername='postgresql')
    for key, value in [('HOST', url.host), ('PORT', url.port or 5432), ('USER', url.username),
                       ('PASSWORD', url.password or ''), ('DB', url.database)]:
        monkeypatch.setenv('POSTGRES_' + key, str(value))
    monkeypatch.delenv('RESEARCH_CHECKPOINT_DATABASE_URL', raising=False)
    case = SimpleNamespace(engine=engine, factory=factory, memory=memory, output=output,
                           url=url.render_as_string(hide_password=False))
    case.before = lambda: write_json(output / '清理前快照.json', snapshot(factory, memory))
    timeline(output, '隔离库已迁移')
    try:
        yield case
    finally:
        try:
            after = snapshot(factory, memory)
            write_json(output / '清理后快照.json', after)
            write_json(output / '验收结果.json', {'口径': '真实迁移PG；Redis替身；通过状态以pytest XML为准', '清理后': after})
        finally:
            generator.close()


def directory(uid, sid):
    return snapshot_root() / safe_component(uid) / safe_component(sid)


def seed_case(case, *, expired=True, rich=True, status='completed', user_id=None):
    """测试程序按外键顺序向隔离库写入目标会话和两类任务，生成真实 saver 数据。"""
    now = utc_now()
    with case.factory.begin() as db:
        first = seed_task(db, user_id=user_id, status=status)
        uid, sid, tid = first.user_id, first.session_id, first.id
        second = seed_task(db, user_id=uid, session_id=sid, status=status)
        second.task_type = 'chat'
        second.input_payload = {'question': '固定聊天问题', 'history': [], 'search_web': False, 'search_knowledge': False}
        session = db.get(ChatSession, sid)
        session.expires_at = now - timedelta(seconds=1) if expired else now + timedelta(days=1)
        tids = [tid, second.id]
        if rich:
            db.add(TaskEvent(task_id=tid, seq=1, intent_id=uuid4(), event_type='task_completed', payload={}))
            db.add(ResearchBudget(task_id=tid, policy={}, baseline={}))
            db.flush()
            attempt, context = str(uuid4()), uuid4()
            db.add(ResearchBudgetAttempt(attempt_id=attempt, task_id=tid, owner_id='验收', fencing_token=1,
                node='test', phase='test', agent='test', started_at=now, lease_until=now, status='completed'))
            db.add(AgentContext(id=context, task_id=tid, agent_name='验收'))
            db.flush()
            db.add(ResearchBudgetCall(call_id=str(uuid4()), attempt_id=attempt, model='test', reserved_tokens=1,
                                     actual_tokens=1, status='completed'))
            db.add(AgentMessage(context_id=context, task_id=tid, seq=1, kind='assistant', call_id=uuid4(),
                               invocation_id=uuid4(), node='test', payload={}, content_hash='test'))
            db.add(AgentRun(task_id=tid, agent_name='验收'))
            kb = KnowledgeBase(id=uuid4(), user_id=uid, name='保留知识库')
            db.add(kb); db.flush()
            db.add(Document(user_id=uid, knowledge_base_id=kb.id, filename='保留文档'))
            db.add(IndustryStats(industry_name='保留行业', metric_name='验收指标', metric_value=1))
            db.add(CompanyData(company_name='保留企业'))
            db.add(PolicyData(policy_name='保留政策', department='测试部门'))
    if rich:
        asyncio.run(seed_checkpoints(case.url, tids))
    path = directory(uid, sid)
    path.mkdir(parents=True)
    (path / '验收原文.html').write_text('研究原文')
    case.memory.redis.setex(case.memory._key(str(uid), str(sid)), 600, '{}')
    case.before()
    return uid, sid, tids


async def seed_checkpoints(url, task_ids):
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from langgraph.checkpoint.base import empty_checkpoint
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    async with await AsyncConnection.connect(url, autocommit=True, row_factory=dict_row) as conn:
        saver = AsyncPostgresSaver(conn)
        for tid in task_ids:
            for ns in ('', '子命名空间'):
                config = {'configurable': {'thread_id': str(tid), 'checkpoint_ns': ns}}
                for version in ('1', '2'):
                    cp = empty_checkpoint()
                    cp['channel_values'] = {'research': {'原文': version}}
                    cp['channel_versions'] = {'research': version}
                    config = await saver.aput(config, cp, {'source': 'update', 'step': int(version), 'parents': {}}, cp['channel_versions'])
                    await saver.aput_writes(config, [('research', {'版本': version})], str(uuid4()))


def assert_absent(case, sid, tids):
    with case.factory() as db:
        assert db.get(ChatSession, sid) is None
        assert not db.scalars(select(Task.id).where(Task.id.in_(tids))).all()
        for table in ('checkpoint_writes', 'checkpoint_blobs', 'checkpoints'):
            assert db.scalar(text(f'SELECT count(*) FROM {table} WHERE thread_id=ANY(CAST(:ids AS text[]))'),
                             {'ids': list(map(str, tids))}) == 0
    assert not any(directory_path.exists() for directory_path in [directory_from_case(case, sid)])


def directory_from_case(case, sid):
    from models.session_purge import SessionPurge
    with case.factory() as db:
        purge = db.get(SessionPurge, sid)
        return directory(purge.user_id, sid)


async def probe_deleted_writes(case, task, execution, *, attempt_id=None, call_id=None, trace_record=None):
    """旧执行上下文尚未读到 lost；逐个实际调用生产持久化入口，记录拒写异常。"""
    from langgraph.checkpoint.base import empty_checkpoint
    from service.deep_research_v2.checkpointer import build_pool, LeaseFencedPostgresSaver
    from service.deep_research_v2.budget_ledger import PostgresRuntimeBudget
    from service.deep_research_v2.delivery import make_commit_result
    from service.deep_research_v2.outline_evidence import save_snapshot
    from service.research_events import task_event
    from service.research_events import ResearchEventRecorder, TaskLeaseLost
    from service.任务执行上下文 import bind_execution
    from service.聊天任务执行 import commit_chat_result
    from service.agent_history import PostgresAgentHistory, HistoryScope, AgentHistoryError, content_hash
    from fastapi import HTTPException
    assert execution.stop_reason is None
    recorder = ResearchEventRecorder(task_id=task.id, session_id=task.session_id, user_id=task.user_id,
                                     turn_id=task.turn_id, lease=task.lease)
    pool = build_pool(case.url); await pool.open()
    refused = {}
    try:
        await pool.wait()
        with bind_execution(execution):
            def sync_refuse(name, call, errors):
                with pytest.raises(errors) as caught: call()
                refused[name] = type(caught.value).__name__
            async def async_refuse(name, call, errors):
                with pytest.raises(errors) as caught: await call()
                refused[name] = type(caught.value).__name__
            sync_refuse('事件', lambda: recorder.record(task_event(recorder.task_id, 1, 'item_started', message='旧执行者')), TaskLeaseLost)
            cp = empty_checkpoint(); cp['channel_values'] = {'research': {}}; cp['channel_versions'] = {'research':'1'}
            saver = LeaseFencedPostgresSaver(pool, lease=task.lease)
            config = {'configurable': {'thread_id':task.id, 'checkpoint_ns':'', 'checkpoint_id':cp['id']}}
            await async_refuse('检查点', lambda: saver.aput(config, cp, {'source':'update','step':1,'parents':{}}, {'research':'1'}), TaskLeaseLost)
            await async_refuse('检查点writes', lambda: saver.aput_writes(config, [('research', {})], str(uuid4())), TaskLeaseLost)
            budget = PostgresRuntimeBudget(pool, task.lease)
            attempt_id, call_id = attempt_id or str(uuid4()), call_id or str(uuid4())
            for name, call in [
                ('预算begin', lambda: budget.begin({'_node':'write'}, 'writing', 'LeadWriter')),
                ('预算observe', lambda: budget.observe(attempt_id, 1)),
                ('预算reserve', lambda: budget.reserve(attempt_id, '替身', 1)),
                ('预算complete', lambda: budget.complete(attempt_id, call_id, {'total_tokens':1})),
                ('预算finish', lambda: budget.finish(attempt_id, 1, 'completed', 1, 1))]:
                await async_refuse(name, call, TaskLeaseLost)
            history = PostgresAgentHistory(case.factory)
            scope = HistoryScope(history, task.id, task.session_id, task.user_id, fencing_token=task.lease.fencing_token)
            for name, call in [
                ('历史追加', lambda: history.append(scope, 'LeadWriter', 'output', {}, str(uuid4()))),
                ('历史摘要', lambda: history.save_summary(scope, 'LeadWriter', expected_version=0, covered_seq=1, summary='旧摘要', metadata={})),
                ('历史外置标记', lambda: history.mark_offloaded(scope, 'LeadWriter', ['旧来源'])),
                ('历史摘要元数据', lambda: history.update_summary_metadata(scope, 'LeadWriter', expected_version=0, expected_summary_hash=content_hash(''), metadata={}))]:
                await async_refuse(name, call, (PermissionError, AgentHistoryError))
            commit = make_commit_result(recorder=recorder, lease=task.lease, task_id=task.id, session_id=task.session_id,
                user_id=task.user_id, turn_id=task.turn_id, session_factory=case.factory)
            final = SimpleNamespace(config={'configurable':{'checkpoint_id':'旧终态'}},
                                    values={'research':{'status':'completed','final_report':'旧报告'}})
            sync_refuse('研究交付', lambda: commit(final), HTTPException)
            sync_refuse('聊天交付', lambda: commit_chat_result(task, execution, recorder, '旧回答', '', []), LookupError)
            sync_refuse('正式档案', lambda: save_snapshot({'_task_id':task.id, '_user_id':task.user_id, 'session_id':task.session_id},
                                                        {'document_id':'旧文档'}), TaskLeaseLost)
            if trace_record is not None:
                from eval.runtime import tracer
                assert tracer.TRACE_ENABLED, '追踪用例必须在开启 EVAL_TRACE_ENABLED=1 的子进程运行'
                before_dropped = execution.trace_dropped
                tracer._write_one(trace_record)
                assert execution.trace_dropped == before_dropped + 1
                refused['PG模型调用追踪'] = '丢弃已排队记录'
        assert execution.stop_reason is None, '拒写应由数据库门禁证明，不能先置本地lost'
        write_json(case.output / '旧执行者拒写结果.json', refused)
        timeline(case.output, '旧执行者逐入口拒写完成', 拒写=refused)
        return refused
    finally:
        await pool.close()
