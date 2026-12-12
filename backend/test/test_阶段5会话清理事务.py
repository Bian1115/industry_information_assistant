"""待 Claude 本机验收：真实 PG 级联、保存点、锁顺序和七天回收。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import delete, event, select, text
from core.time_utils import utc_now
from models import ChatSession, Task, User
from models.session_purge import SessionPurge
from service import session_retention_service as retention
from 阶段5测试数据 import stage5, seed_case, snapshot, write_json, assert_absent, directory


def test_完成研究过期后清理全部所属数据(stage5):
    uid, sid, tids = seed_case(stage5)
    control_uid, control_sid, control_tids = seed_case(stage5, expired=False)
    before = snapshot(stage5.factory, stage5.memory)
    result = retention.cleanup_expired_sessions()
    after = snapshot(stage5.factory, stage5.memory)
    write_json(stage5.output / '清理前快照.json', before)
    assert result.db_deleted == 1 and result.purges_done == 1 and result.purges_failed == 0
    assert_absent(stage5, sid, tids)
    # 目标业务行消失，对照的两任务/消息、预算、历史和调用记录完整保留。
    for table in ('chat_sessions', 'tasks', 'chat_messages', 'task_events', 'research_budgets',
                  'research_budget_attempts', 'research_budget_calls', 'agent_contexts', 'agent_messages', 'agent_runs',
                  'checkpoints', 'checkpoint_writes', 'checkpoint_blobs'):
        assert after['各表行数'][table] * 2 == before['各表行数'][table], table
    for table in ('users', 'knowledge_bases', 'documents', 'industry_stats', 'company_data', 'policy_data', 'checkpoint_migrations'):
        if table in before['各表行数']: assert before['各表行数'][table] == after['各表行数'][table]
    with stage5.factory() as db:
        purge = db.get(SessionPurge, sid)
        assert purge.status == 'done' and purge.attempts == 1 and set(purge.task_ids) == set(tids)
        assert db.get(ChatSession, control_sid) is not None and db.get(User, uid) is not None
    assert stage5.memory.redis.get(stage5.memory._key(str(uid), str(sid))) is None
    assert stage5.memory.redis.get(stage5.memory._key(str(control_uid), str(control_sid))) is not None
    assert directory(control_uid, control_sid).exists()


def test_检查点失败保留清单并在下轮重试(stage5):
    uid, sid, tids = seed_case(stage5)
    before = snapshot(stage5.factory)
    def fail_second(conn, cursor, statement, *args):
        if statement.startswith('DELETE FROM checkpoint_blobs'):
            # 真正让 PostgreSQL 事务进入错误状态，不能以Python异常替代保存点恢复。
            cursor.execute('SELECT 1 / 0')
    event.listen(stage5.engine, 'before_cursor_execute', fail_second)
    try: first = retention.cleanup_expired_sessions()
    finally: event.remove(stage5.engine, 'before_cursor_execute', fail_second)
    assert first.db_deleted == 1 and first.purges_failed == 1
    with stage5.factory() as db:
        row = db.get(SessionPurge, sid)
        assert (row.status, row.attempts, row.completed_at) == ('failed', 1, None)
        assert '检查点' in row.last_error
        assert db.get(ChatSession, sid) is None
    after = snapshot(stage5.factory)
    for table in ('checkpoints', 'checkpoint_writes', 'checkpoint_blobs'):
        assert after['各表行数'][table] == before['各表行数'][table] > 0
    assert directory(uid, sid).exists()
    second = retention.cleanup_expired_sessions()
    assert second.db_deleted == 0 and second.purges_done == 1
    assert_absent(stage5, sid, tids)
    with stage5.factory() as db:
        row = db.get(SessionPurge, sid)
        assert (row.status, row.attempts, row.last_error) == ('done', 2, None)


@pytest.mark.parametrize('point', ['清单flush后', 'DELETE后', 'commit前'])
def test_事务A任一提交前故障全部回滚(stage5, monkeypatch, point):
    uid, sid, tids = seed_case(stage5, expired=False)
    before = snapshot(stage5.factory, stage5.memory)
    if point == 'commit前':
        # 连接 commit 事件在实际 DBAPI commit 前触发。
        target, name = stage5.engine, 'commit'
        def callback(conn):
            raise RuntimeError('受控commit前故障')
    else:
        target, name = stage5.engine, 'after_cursor_execute'
        def callback(conn, cursor, statement, *args):
            if (point == '清单flush后' and statement.startswith('INSERT INTO session_purges')) or (
                    point == 'DELETE后' and statement.startswith('DELETE FROM chat_sessions')):
                raise RuntimeError('受控A故障')
    event.listen(target, name, callback)
    try:
        with pytest.raises(RuntimeError): retention.delete_session_with_purge(sid, uid)
    finally: event.remove(target, name, callback)
    assert snapshot(stage5.factory, stage5.memory) == before


def test_全部任务按UUID升序锁且所有状态进入清单(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False, rich=False)
    from 阶段3测试数据 import seed_task
    with stage5.factory.begin() as db:
        for status in ('queued', 'running', 'failed', 'cancelled'):
            tids.append(seed_task(db, session_id=sid, user_id=uid, status=status).id)
    observed = []
    original = retention._lock_tasks
    def lock(db, ids):
        observed.extend(ids); return original(db, ids)
    monkeypatch.setattr(retention, '_lock_tasks', lock)
    retention.delete_session_with_purge(sid, uid)
    assert observed == sorted(tids)
    with stage5.factory() as db: assert db.get(SessionPurge, sid).task_ids == sorted(tids)


@pytest.mark.parametrize('kind', ['任务', '会话'])
def test_一行忙整体回滚手动503后台下轮再删(stage5, monkeypatch, kind):
    uid, sid, tids = seed_case(stage5, rich=False)
    monkeypatch.setattr(retention.time, 'sleep', lambda _: None)
    # 手动入口需要有效会话；同一行锁在自动到期之后仍保持。
    with stage5.factory.begin() as db: db.get(ChatSession, sid).expires_at = utc_now() + timedelta(hours=1)
    with stage5.factory() as locker:
        locker.scalar(select(Task if kind == '任务' else ChatSession).where(
            Task.id == sorted(tids)[-1] if kind == '任务' else ChatSession.id == sid).with_for_update())
        with pytest.raises(HTTPException) as caught: retention.delete_session_with_purge(sid, uid)
        assert caught.value.status_code == 503 and caught.value.headers['Retry-After'] == '1'
        with stage5.factory() as observer:
            assert observer.get(SessionPurge, sid) is None
            # 即使最末任务忙，之前任务的锁也已经回滚释放。
            observer.scalar(select(Task).where(Task.id == sorted(tids)[0]).with_for_update(nowait=True))
    with stage5.factory.begin() as db: db.get(ChatSession, sid).expires_at = utc_now() - timedelta(seconds=1)
    with stage5.factory() as locker:
        locker.scalar(select(Task).where(Task.id == tids[0]).with_for_update())
        result = retention.cleanup_expired_sessions()
        assert result.skipped_locked == 1 and result.db_deleted == 0
    assert retention.cleanup_expired_sessions().db_deleted == 1


def test_任务集合变化回滚后重新扫描(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False, rich=False)
    original = retention._lock_tasks
    first = [True]
    def insert_between_scan_and_lock(db, ids):
        if first[0]:
            first[0] = False
            from 阶段3测试数据 import seed_task
            with stage5.factory.begin() as other:
                tids.append(seed_task(other, user_id=uid, session_id=sid).id)
        return original(db, ids)
    monkeypatch.setattr(retention, '_lock_tasks', insert_between_scan_and_lock)
    pauses = Mock(); monkeypatch.setattr(retention.time, 'sleep', pauses)
    retention.delete_session_with_purge(sid, uid)
    assert pauses.call_count == 1
    with stage5.factory() as db: assert set(db.get(SessionPurge, sid).task_ids) == set(tids)


def test_未过期与先续期会话完整保留(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False)
    before = snapshot(stage5.factory, stage5.memory)
    assert retention.cleanup_expired_sessions().db_deleted == 0
    assert snapshot(stage5.factory, stage5.memory) == before
    # 模拟调度器在稍后的截止时间扫描；消息提交时会话仍有效。
    cutoff = utc_now() + timedelta(seconds=1)
    with stage5.factory.begin() as db: db.get(ChatSession, sid).expires_at = cutoff
    original = retention._lock_tasks
    def renew_before_lock(db, ids):
        from service.conversation_service import ConversationService
        service = ConversationService.__new__(ConversationService); service.session_memory = Mock()
        with stage5.factory() as other:
            row = other.get(ChatSession, sid)
            service.save_user_message(other, row, str(uuid4()), '先提交续期')
        return original(db, ids)
    monkeypatch.setattr(retention, '_lock_tasks', renew_before_lock)
    assert retention.cleanup_expired_sessions(now=cutoff).db_deleted == 0
    with stage5.factory() as db: assert db.get(SessionPurge, sid) is None and db.get(ChatSession, sid) is not None


def test_自动清理到期精确边界(stage5):
    uid, sid, tids = seed_case(stage5, rich=False)
    _, other, _ = seed_case(stage5, rich=False)
    cutoff = utc_now()
    with stage5.factory.begin() as db:
        db.get(ChatSession, sid).expires_at = cutoff
        db.get(ChatSession, other).expires_at = cutoff + timedelta(microseconds=1)
    assert retention.cleanup_expired_sessions(now=cutoff).db_deleted == 1
    with stage5.factory() as db: assert db.get(ChatSession, other) is not None


def test_双清理者仅生成一份清单(stage5):
    uid, sid, tids = seed_case(stage5, expired=False)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: retention.delete_session_with_purge(sid, uid), range(2)))
    assert sum(r.db_deleted for r in results) == 1
    with stage5.factory() as db:
        assert len(db.scalars(select(SessionPurge)).all()) == 1
        assert db.get(SessionPurge, sid).attempts == 1
    assert_absent(stage5, sid, tids)


def test_清单不覆盖且会话仍在时报一致性错误(stage5):
    uid, sid, tids = seed_case(stage5, expired=False)
    with stage5.factory.begin() as db:
        db.add(SessionPurge(session_id=sid, user_id=uid, task_ids=[], status='pending', attempts=7))
    with pytest.raises(retention.PurgeConsistencyError): retention.delete_session_with_purge(sid, uid)
    retention._process_one_purge(session_id=sid)
    with stage5.factory() as db:
        row = db.get(SessionPurge, sid)
        assert row.task_ids == [] and row.attempts == 7 and row.status == 'failed'
        assert db.get(ChatSession, sid) is not None
    assert directory(uid, sid).exists()


def test_done仅按完成时间超过七天回收(stage5, caplog):
    now = utc_now()
    ids = [uuid4() for _ in range(6)]
    specs = [('done', now-timedelta(days=7, microseconds=1)), ('done', now-timedelta(days=7)),
             ('done', None), ('pending', now-timedelta(days=8)), ('failed', now-timedelta(days=8)),
             ('done', now-timedelta(hours=1))]
    with stage5.factory.begin() as db:
        for sid, (status, completed) in zip(ids, specs):
            db.add(SessionPurge(session_id=sid, user_id=uuid4(), task_ids=[], status=status, attempts=0,
                                completed_at=completed, created_at=now-timedelta(days=30)))
    assert retention._prune_completed_purges(now=now) == 1
    with stage5.factory() as db:
        assert db.get(SessionPurge, ids[0]) is None
        assert all(db.get(SessionPurge, sid) is not None for sid in ids[1:])
    assert '没有 completed_at' in caplog.text


def test_失败轮转与pending各有名额且每轮只试一次(stage5, monkeypatch):
    ids = [uuid4() for _ in range(5)]
    with stage5.factory.begin() as db:
        for index, sid in enumerate(ids):
            db.add(SessionPurge(session_id=sid, user_id=uuid4(), task_ids=[], status='pending' if index == 4 else 'failed',
                                attempts=index))
    monkeypatch.setattr(stage5.memory, 'invalidate', Mock(side_effect=RuntimeError('持续失败')))
    stats = retention.cleanup_expired_sessions(batch_size=2)
    assert stats.purges_failed == 2
    with stage5.factory() as db:
        assert db.get(SessionPurge, ids[4]).attempts == 5
        assert db.get(SessionPurge, ids[0]).attempts == 1
    retention.cleanup_expired_sessions(batch_size=5)
    with stage5.factory() as db:
        assert [db.get(SessionPurge, sid).attempts for sid in ids] == [2, 2, 3, 4, 6]


def test_短SQL超时确实设置(stage5):
    with stage5.factory.begin() as db:
        retention._set_timeouts(db)
        assert db.scalar(text('SHOW lock_timeout')) == '3s'
        assert db.scalar(text('SHOW statement_timeout')) == '5s'


def test_检查点缺表不得悄悄完成(stage5):
    uid, sid, tids = seed_case(stage5)
    with stage5.engine.begin() as conn: conn.execute(text('DROP TABLE checkpoint_blobs'))
    result = retention.cleanup_expired_sessions()
    assert result.db_deleted == 1 and result.purges_failed == 1
    with stage5.factory() as db: assert db.get(SessionPurge, sid).status == 'failed'


def test_补清断连保留原持久清单(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False)
    original = retention._try_own_purge
    monkeypatch.setattr(retention, '_try_own_purge', lambda *a: None)
    retention.delete_session_with_purge(sid, uid)
    monkeypatch.setattr(retention, '_try_own_purge', original)
    def disconnect(db, ids):
        db.connection().invalidate()
        raise RuntimeError('受控连接断开')
    monkeypatch.setattr(retention, '_delete_task_checkpoints', disconnect)
    with pytest.raises(Exception): retention._process_one_purge(session_id=sid)
    with stage5.factory() as db:
        row = db.get(SessionPurge, sid)
        assert row.status == 'pending' and row.attempts == 0


def test_任务集合连续变化耗尽后后台可再删(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False, rich=False)
    original = retention._lock_tasks
    from 阶段3测试数据 import seed_task
    def change(db, ids):
        with stage5.factory.begin() as other:
            tids.append(seed_task(other, user_id=uid, session_id=sid).id)
        original(db, ids)
    monkeypatch.setattr(retention, '_lock_tasks', change)
    monkeypatch.setattr(retention.time, 'sleep', lambda _: None)
    with pytest.raises(HTTPException) as caught: retention.delete_session_with_purge(sid, uid)
    assert caught.value.status_code == 503
    with stage5.factory() as db:
        assert db.get(ChatSession, sid) is not None and db.get(SessionPurge, sid) is None
    monkeypatch.setattr(retention, '_lock_tasks', original)
    with stage5.factory.begin() as db: db.get(ChatSession, sid).expires_at = utc_now()-timedelta(seconds=1)
    assert retention.cleanup_expired_sessions().db_deleted == 1
    with stage5.factory() as db: assert set(db.get(SessionPurge, sid).task_ids) == set(tids)


def test_新建任务与删除竞争不漏收也不产生孤儿(stage5):
    import threading
    from sqlalchemy.exc import IntegrityError
    from 阶段3测试数据 import seed_task
    uid, sid, tids = seed_case(stage5, expired=False, rich=False)
    deleted, release, inserting = threading.Event(), threading.Event(), threading.Event()
    def hold_delete(conn, cursor, statement, *args):
        if statement.startswith('DELETE FROM chat_sessions'):
            deleted.set(); assert release.wait(5)
    def mark_insert(conn, cursor, statement, *args):
        if statement.startswith('INSERT INTO tasks'): inserting.set()
    def insert_task():
        with stage5.factory.begin() as db:
            retention._set_timeouts(db)
            seed_task(db, user_id=uid, session_id=sid)
    event.listen(stage5.engine, 'after_cursor_execute', hold_delete)
    event.listen(stage5.engine, 'before_cursor_execute', mark_insert)
    try:
        with ThreadPoolExecutor(2) as pool:
            deleting = pool.submit(retention.delete_session_with_purge, sid, uid)
            try:
                assert deleted.wait(3)
                new_task = pool.submit(insert_task)
                assert inserting.wait(3)
                assert not new_task.done()
            finally: release.set()
            assert deleting.result(timeout=5).db_deleted == 1
            with pytest.raises(IntegrityError): new_task.result(timeout=5)
    finally:
        release.set()
        event.remove(stage5.engine, 'after_cursor_execute', hold_delete)
        event.remove(stage5.engine, 'before_cursor_execute', mark_insert)
    assert_absent(stage5, sid, tids)
    with stage5.factory() as db: assert not db.scalars(select(Task.id)).all()


def test_清单被锁跳过不计attempts且不重复库外操作(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False)
    monkeypatch.setattr(retention, '_try_own_purge', lambda *a: None)
    retention.delete_session_with_purge(sid, uid)
    remove = Mock(); monkeypatch.setattr('service.research_snapshot_retention.remove_session_snapshots', remove)
    with stage5.factory() as locker:
        locker.scalar(select(SessionPurge).where(SessionPurge.session_id == sid).with_for_update())
        assert retention._process_one_purge(session_id=sid) is None
        remove.assert_not_called()
    with stage5.factory() as db: assert db.get(SessionPurge, sid).attempts == 0
    assert retention._process_one_purge(session_id=sid)[1] == 'done'


def test_空资源重复补清成功且七天后重复删除404(stage5):
    uid, sid, tids = seed_case(stage5, expired=False)
    retention.delete_session_with_purge(sid, uid)
    with stage5.factory.begin() as db:
        row = db.get(SessionPurge, sid); row.status = 'failed'; row.completed_at = None
    assert retention._process_one_purge(session_id=sid)[1] == 'done'
    with stage5.factory.begin() as db:
        row = db.get(SessionPurge, sid)
        assert row.attempts == 2
        row.completed_at = utc_now()-timedelta(days=8)
    assert retention._prune_completed_purges() == 1
    with pytest.raises(HTTPException) as caught: retention.delete_session_with_purge(sid, uid)
    assert caught.value.status_code == 404
