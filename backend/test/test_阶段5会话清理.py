"""离线异常分支、严格删除和已知回填风险；不证明 PostgreSQL 行锁。"""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError
from service import session_retention_service as retention
from service import 任务执行器 as worker
from service.agent_history import AgentHistoryError
from service.session_memory_service import RedisSessionMemoryService
from test_session_memory import FakeRedis, FakeTokenCounter, FakeDb, make_message
from 阶段4测试数据 import claimed


@pytest.mark.parametrize('enabled,backoff', [(False, False), (True, True), (True, False)])
def test_禁用退避仍严格删除唯一键(enabled, backoff):
    redis = FakeRedis()
    memory = RedisSessionMemoryService(redis_client=redis, token_counter=FakeTokenCounter(), enabled=enabled)
    memory._redis_retry_after = float('inf') if backoff else 0
    key = memory._key('用户', '会话')
    redis.values.update({key: '{}', '其他键': '{}'})
    memory.invalidate(user_id='用户', session_id='会话')
    redis.delete = Mock(return_value=0)  # Redis明确报告键不存在，也应成功。
    memory.invalidate(user_id='用户', session_id='会话')
    redis.delete.assert_called_once_with(key)
    assert redis.values == {'其他键': '{}'}


def test_Redis失败必须抛出(monkeypatch):
    redis = FakeRedis()
    redis.delete = Mock(side_effect=RedisConnectionError('受控连接失败'))
    memory = RedisSessionMemoryService(redis_client=redis, token_counter=FakeTokenCounter(), enabled=False)
    with pytest.raises(RedisConnectionError):
        memory.invalidate(user_id='用户', session_id='会话')
    assert memory._redis_retry_after > 0


@pytest.mark.parametrize('error', [PermissionError, OSError])
def test_目录错误向外抛出(monkeypatch, error):
    from service import research_snapshot_retention as snapshots
    monkeypatch.setattr(snapshots.shutil, 'rmtree', Mock(side_effect=error('受控IO失败')))
    with pytest.raises(error): snapshots.remove_session_snapshots('用户', '会话')


def test_只删指定目录且缺失成功(tmp_path, monkeypatch):
    from service.research_snapshot_retention import remove_session_snapshots
    from service.deep_research_v2.outline_evidence import safe_component
    monkeypatch.setenv('RESEARCH_SNAPSHOT_DIR', str(tmp_path))
    parent = tmp_path / safe_component('用户')
    path = parent / safe_component('会话'); path.mkdir(parents=True)
    (path / '原文.txt').write_text('原文')
    other = parent / safe_component('对照'); other.mkdir()
    remove_session_snapshots('用户', '会话'); remove_session_snapshots('用户', '会话')
    assert parent.exists() and other.exists() and not path.exists()


@pytest.mark.parametrize('stage', ['档案目录', 'Redis'])
def test_目录和Redis失败不得标完成(monkeypatch, stage):
    """事务替身只证明状态分支；保存点恢复另由 PG 用例验证。"""
    from contextlib import nullcontext
    from models.session_purge import SessionPurge
    purge = SimpleNamespace(session_id=uuid4(), user_id=uuid4(), task_ids=[], attempts=0,
                            status='pending', last_error=None, completed_at=None)
    db = Mock()
    db.__enter__ = Mock(return_value=db); db.__exit__ = Mock(return_value=False)
    db.begin.return_value = nullcontext(); db.begin_nested.return_value = nullcontext()
    db.scalar.return_value = purge; db.get.return_value = None
    monkeypatch.setattr(retention, 'SessionLocal', lambda: db)
    directory = Mock(side_effect=PermissionError('受控失败') if stage == '档案目录' else None)
    redis = Mock(side_effect=RedisConnectionError('受控失败') if stage == 'Redis' else None)
    monkeypatch.setattr('service.research_snapshot_retention.remove_session_snapshots', directory)
    monkeypatch.setattr('service.session_memory_service.get_session_memory_service', lambda: SimpleNamespace(invalidate=redis))
    assert retention._process_one_purge() == (purge.session_id, 'failed')
    assert (purge.status, purge.attempts, purge.completed_at) == ('failed', 1, None)
    assert stage in purge.last_error


def test_每轮失败只试一次且不妨碍后续清单(monkeypatch):
    failed, pending = uuid4(), uuid4()
    calls = []
    def process(*, status, exclude):
        calls.append((status, set(exclude)))
        ident = pending if status == 'pending' else failed
        return None if ident in exclude else (ident, 'failed' if status == 'pending' else 'done')
    monkeypatch.setattr(retention, '_process_one_purge', process)
    stats, excluded = retention.CleanupStats(), set()
    retention._consume_purges(8, excluded, stats)
    assert excluded == {failed, pending} and (stats.purges_done, stats.purges_failed) == (1, 1)
    assert {'pending', 'failed'} <= {kind for kind, _ in calls}


def test_无新过期仍补清并回收(monkeypatch):
    db = Mock(); db.__enter__ = Mock(return_value=db); db.__exit__ = Mock(return_value=False)
    db.execute.return_value.all.return_value = []
    monkeypatch.setattr(retention, 'SessionLocal', lambda: db)
    consume = Mock(); prune = Mock(return_value=2)
    monkeypatch.setattr(retention, '_consume_purges', consume)
    monkeypatch.setattr(retention, '_prune_completed_purges', prune)
    result = retention.cleanup_expired_sessions()
    consume.assert_called_once(); prune.assert_called_once()
    assert result.pruned == 2 and result.db_deleted == 0


@pytest.mark.parametrize('state', ['55P03', '40P01', '40001', '57014', '任务集合变化'])
def test_删除冲突最多三次且先回滚再短等待(monkeypatch, state):
    exc = retention._TaskSetChanged() if state == '任务集合变化' else OperationalError(
        '受控语句', {}, SimpleNamespace(pgcode=state))
    transaction = Mock(side_effect=exc); pauses = Mock()
    monkeypatch.setattr(retention, '_delete_session_transaction', transaction)
    monkeypatch.setattr(retention.time, 'sleep', pauses)
    with pytest.raises(HTTPException) as caught: retention.delete_session_with_purge(uuid4(), uuid4())
    assert caught.value.status_code == 503 and caught.value.headers == {'Retry-After': '1'}
    assert transaction.call_count == 3 and [c.args[0] for c in pauses.call_args_list] == [.05, .1]


def test_非竞争数据库错误不重试(monkeypatch):
    error = OperationalError('受控语句', {}, SimpleNamespace(pgcode='42501'))
    transaction = Mock(side_effect=error)
    monkeypatch.setattr(retention, '_delete_session_transaction', transaction)
    with pytest.raises(OperationalError): retention.delete_session_with_purge(uuid4(), uuid4())
    assert transaction.call_count == 1


def test_补清断连不能推翻已提交删除(monkeypatch):
    monkeypatch.setattr(retention, '_delete_session_transaction', lambda *a: True)
    monkeypatch.setattr(retention, '_process_one_purge', Mock(side_effect=RuntimeError('连接断开')))
    result = retention.delete_session_with_purge(uuid4(), uuid4())
    assert result.db_deleted == 1 and result.errors == 1 and result.purges_done == 0


@pytest.mark.parametrize('semantic', [False, True])
def test_删除后在途缓存仍可能回填(monkeypatch, semantic):
    """暂停两个 get_context 发布点：DEL 后旧请求仍 SET 并重开 TTL，此风险保留。"""
    monkeypatch.setenv('CONTEXT_COMPRESSION_ENABLED', '1')
    monkeypatch.setenv('SEMANTIC_CONTEXT_ENABLED', str(semantic).lower())
    redis = FakeRedis()
    memory = RedisSessionMemoryService(redis_client=redis, token_counter=FakeTokenCounter(), ttl_seconds=600)
    uid, sid = str(uuid4()), str(uuid4())
    db = FakeDb([make_message(0, 'user', '旧消息')])
    exists = [True]
    original_require = memory._require_owned_session
    def require(*a, **kw):
        if not exists[0]: raise LookupError('数据库会话已删除')
        return original_require(*a, **kw)
    monkeypatch.setattr(memory, '_require_owned_session', require)
    if semantic:
        prepared = SimpleNamespace(config_fingerprint='受控配置', last_message_id='消息', semantic_context_version=1,
            messages=[{'role':'user','content':'旧消息'}], original_tokens=3, compacted_tokens=3,
            summarized_messages=0, metrics={})
        monkeypatch.setattr('service.semantic_context_service.prepare_semantic_context', lambda *a, **kw: prepared)
    publish = memory._write_payload
    def paused_publish(key, payload):
        exists[0] = False  # 模拟 PG 删除提交；离线不把该替身作为 PG 保证。
        memory.invalidate(user_id=uid, session_id=sid)
        assert redis.get(key) is None
        return publish(key, payload)
    monkeypatch.setattr(memory, '_write_payload', paused_publish)
    memory.get_context(db, user_id=uid, session_id=sid)
    key = memory._key(uid, sid)
    assert redis.get(key) is not None and redis.ttls[key] == 600
    with pytest.raises(LookupError): memory.get_context(db, user_id=uid, session_id=sid)


@pytest.mark.asyncio
@pytest.mark.parametrize('entry', ['工作', '控制', '收尾'])
async def test_任务删除日志为info且单轮去重(monkeypatch, caplog, entry):
    task, execution = claimed()
    monkeypatch.setattr(worker, '_task_was_deleted', lambda _: True)
    monkeypatch.setattr(worker, 'CONTROL_SECONDS', .001)
    async def handler(*a):
        if entry == '控制': await asyncio.Event().wait()
        raise worker.TaskLeaseLost('受控失权') if entry == '工作' else ValueError('受控业务错误')
    if entry == '控制': execution.refresh = AsyncMock(side_effect=[None, worker.TaskLeaseLost('任务不存在')])
    if entry == '收尾': monkeypatch.setattr(worker, 'finish_task', Mock(side_effect=worker.TaskLeaseLost('任务不存在')))
    executor = worker.TaskExecutor(None, handlers={'research': handler})
    with caplog.at_level(logging.INFO):
        await asyncio.wait_for(executor.run_claimed_task(task, execution), 2)
    records = [r for r in caplog.records if '任务已删除，正常停止' in r.message]
    assert len(records) == 1 and records[0].levelno == logging.INFO and not records[0].exc_info
    if entry != '收尾': assert not [r for r in caplog.records if r.exc_info]
    else: assert not [r for r in caplog.records if '任务收尾失去执行权' in r.message]


@pytest.mark.asyncio
@pytest.mark.parametrize('result', [False, RuntimeError('只读查询失败')])
async def test_行仍在或查询失败不冒充删除(monkeypatch, caplog, result):
    _, execution = claimed()
    monkeypatch.setattr(worker, '_task_was_deleted', Mock(side_effect=result if isinstance(result, Exception) else None,
                                                        return_value=result))
    assert not await worker.TaskExecutor(None)._log_lease_lost(execution)
    assert '任务已删除，正常停止' not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', [LookupError('聊天任务已删除'), HTTPException(404, '研究任务不存在'),
                                     AgentHistoryError('历史门禁包装错误')])
async def test_非TaskLeaseLost保留原异常日志边界(monkeypatch, caplog, failure):
    task, execution = claimed()
    async def handler(*a): raise failure
    monkeypatch.setattr(worker, '_task_was_deleted', lambda _: True)
    monkeypatch.setattr(worker, 'finish_task', Mock(side_effect=worker.TaskLeaseLost('任务已消失')))
    await worker.TaskExecutor(None, handlers={'research':handler}).run_claimed_task(task, execution)
    assert any('任务执行失败' in r.message and r.exc_info for r in caplog.records)
    assert not any('任务收尾失去执行权' in r.message for r in caplog.records)
