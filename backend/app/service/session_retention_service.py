"""会话与清理清单同事务删除；提交后由持行锁的消费者补清其他存储。"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import delete, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError, TimeoutError as DatabaseTimeoutError

from core.database import SessionLocal
from core.time_utils import as_utc, db_now, utc_now
from models.chat import ChatSession
from models.task import Task
from models.session_purge import SessionPurge

logger = logging.getLogger(__name__)
RETRY_DELAYS = (0.05, 0.1)
RETRY_SQLSTATES = {'55P03', '40P01', '40001', '57014'}


@dataclass
class CleanupStats:
    db_deleted: int = 0
    purges_done: int = 0
    purges_failed: int = 0
    skipped_locked: int = 0
    skipped_sessions: int = 0
    pruned: int = 0
    errors: int = 0

    def add(self, other):
        for field in fields(self):
            setattr(self, field.name, getattr(self, field.name) + getattr(other, field.name))


class _TaskSetChanged(Exception):
    pass


class PurgeConsistencyError(RuntimeError):
    pass


def _sqlstate(exc):
    return getattr(exc.orig, 'sqlstate', None) or getattr(exc.orig, 'pgcode', None)


def _set_timeouts(db):
    # NOWAIT 不限制外键级联内部的等待；数据库自身限制锁与语句耗时。
    db.execute(text("SET LOCAL lock_timeout = '3s'"))
    db.execute(text("SET LOCAL statement_timeout = '5s'"))


def _task_ids(db, session_id):
    return list(db.scalars(select(Task.id).where(Task.session_id == session_id).order_by(Task.id)))


def _lock_tasks(db, task_ids):
    # 所有消费者按同一 UUID 顺序逐行取锁；任一失败由外层回滚全部已取锁。
    for task_id in task_ids:
        db.scalar(select(Task).where(Task.id == task_id).execution_options(populate_existing=True)
                  .with_for_update(nowait=True))


def _missing_session(db, session_id, user_id, manual):
    purge = db.get(SessionPurge, session_id)
    if manual and (purge is None or purge.user_id != user_id):
        raise HTTPException(404, '会话不存在')
    return False


def _delete_session_transaction(session_id, user_id, cutoff):
    """服务先结束候选读取，再开事务 A，任务锁必须早于会话锁。"""
    with SessionLocal() as scan:
        candidate = scan.get(ChatSession, session_id)
        if candidate is None:
            return _missing_session(scan, session_id, user_id, cutoff is None)
        if candidate.user_id != user_id or (cutoff is None and as_utc(candidate.expires_at) <= utc_now()):
            if cutoff is None:
                raise HTTPException(404, '会话不存在')
            return False
        candidate_ids = _task_ids(scan, session_id)
    with SessionLocal() as db, db.begin():
        _set_timeouts(db)
        _lock_tasks(db, candidate_ids)
        session = db.scalar(select(ChatSession).where(ChatSession.id == session_id)
                            .execution_options(populate_existing=True).with_for_update(nowait=True))
        if session is None:
            return _missing_session(db, session_id, user_id, cutoff is None)
        # 锁后使用新查询；不能从候选或 SQLAlchemy 对象缓存判断有效期/任务集合。
        if session.user_id != user_id or (cutoff is None and as_utc(session.expires_at) <= utc_now()):
            if cutoff is None:
                raise HTTPException(404, '会话不存在')
            return False
        if cutoff is not None and as_utc(session.expires_at) > cutoff:
            return False
        if _task_ids(db, session_id) != candidate_ids:
            raise _TaskSetChanged()
        if db.get(SessionPurge, session_id) is not None:
            raise PurgeConsistencyError('会话仍存在且已有清理清单')
        db.add(SessionPurge(session_id=session_id, user_id=user_id, task_ids=candidate_ids,
                            status='pending', attempts=0, last_error=None, completed_at=None))
        db.flush()
        db.execute(delete(ChatSession.__table__).where(ChatSession.id == session_id))
        # db.begin 的退出提交 A；提交失败时调用方不会开始库外清理。
    return True


def _reconcile_conflict(session_id, user_id, manual):
    # 主键冲突绝不覆盖旧清单；先回滚 A，再用新的事务核对两行。
    with SessionLocal() as db:
        session = db.get(ChatSession, session_id)
        purge = db.get(SessionPurge, session_id)
        if session is not None:
            if purge is not None:
                raise PurgeConsistencyError('会话仍存在且已有清理清单')
            raise PurgeConsistencyError('登记清单发生非预期约束冲突')
        return _missing_session(db, session_id, user_id, manual)


def _delete_task_checkpoints(db, task_ids):
    if not task_ids:
        return
    params = {'thread_ids': [str(task_id) for task_id in task_ids]}
    for table in ('checkpoint_writes', 'checkpoint_blobs', 'checkpoints'):
        db.execute(text(f'DELETE FROM {table} WHERE thread_id = ANY(CAST(:thread_ids AS text[]))'), params)


def _process_one_purge(*, session_id=None, status=None, exclude=()):
    """事务 B 持清单行锁直至线程完成三项清理并提交，不锁任务或会话。"""
    from service.research_snapshot_retention import remove_session_snapshots
    from service.session_memory_service import get_session_memory_service

    with SessionLocal() as db, db.begin():
        _set_timeouts(db)
        query = select(SessionPurge).where(SessionPurge.status.in_(('pending', 'failed')))
        if session_id is not None:
            query = query.where(SessionPurge.session_id == session_id)
        if status is not None:
            query = query.where(SessionPurge.status == status)
        if exclude:
            query = query.where(SessionPurge.session_id.not_in(exclude))
        purge = db.scalar(query.order_by(SessionPurge.attempts, SessionPurge.created_at, SessionPurge.session_id)
                          .with_for_update(skip_locked=True).limit(1))
        if purge is None:
            return None
        sid, stage = purge.session_id, '核对会话'
        outcome = 'failed'
        try:
            if db.get(ChatSession, sid) is not None:
                raise PurgeConsistencyError('会话仍存在，拒绝库外删除')
            purge.attempts += 1
            stage = '检查点'
            # PG 语句报错后先由保存点回滚，使外层事务还能保存 failed。
            with db.begin_nested():
                _delete_task_checkpoints(db, purge.task_ids)
            stage = '档案目录'
            remove_session_snapshots(str(purge.user_id), str(sid))
            stage = 'Redis'
            get_session_memory_service().invalidate(user_id=str(purge.user_id), session_id=str(sid))
            purge.status, purge.last_error = 'done', None
            purge.completed_at = db.scalar(select(db_now()))
            outcome = 'done'
        except Exception as exc:
            logger.exception('会话补清失败 session=%s 阶段=%s', sid, stage)
            purge.status, purge.completed_at = 'failed', None
            # 不把连接串、供应商原文等异常文本持久化；阶段和异常类型足够定位运维堆栈。
            purge.last_error = f'{stage}: {type(exc).__name__}: 清理未完成，请检查运维日志'
    return sid, outcome  # 只有外层 commit 成功才报告完成/失败。


def _try_own_purge(session_id, stats):
    try:
        result = _process_one_purge(session_id=session_id)
        if result:
            setattr(stats, 'purges_' + result[1], getattr(stats, 'purges_' + result[1]) + 1)
        else:
            with SessionLocal() as db:
                status = db.scalar(select(SessionPurge.status).where(SessionPurge.session_id == session_id))
            if status in ('pending', 'failed'):
                stats.skipped_locked += 1
    except Exception:
        # A 已提交，B 断连或无法提交错误时保留原清单；HTTP 仍可返回 204。
        stats.errors += 1
        logger.exception('补清结果无法提交，保留原清单等待下轮 session=%s', session_id)


def delete_session_with_purge(session_id, user_id, *, cutoff: datetime | None = None):
    """手动删除 cutoff=None；自动删除传扫描截止时间。服务在当前线程新建数据库会话。"""
    try:
        sid, uid = UUID(str(session_id)), UUID(str(user_id))
    except ValueError:
        raise HTTPException(400, '无效的会话ID格式')
    cutoff = as_utc(cutoff) if cutoff is not None else None
    stats = CleanupStats()
    for attempt in range(3):
        try:
            deleted = _delete_session_transaction(sid, uid, cutoff)
            break
        except DatabaseTimeoutError as exc:
            raise HTTPException(503, '数据库连接暂不可用，请重试', headers={'Retry-After': '1'}) from exc
        except IntegrityError:
            deleted = _reconcile_conflict(sid, uid, cutoff is None)
            break
        except (_TaskSetChanged, DBAPIError) as exc:
            retryable = isinstance(exc, _TaskSetChanged) or _sqlstate(exc) in RETRY_SQLSTATES
            if not retryable:
                if isinstance(exc, DBAPIError) and (exc.connection_invalidated or (_sqlstate(exc) or '').startswith('08')
                        or (isinstance(exc, OperationalError) and _sqlstate(exc) is None)):
                    raise HTTPException(503, '数据库暂不可用，请重试', headers={'Retry-After': '1'}) from exc
                raise
            if attempt == 2:
                if cutoff is None:
                    raise HTTPException(503, '会话正在使用，请稍后重试', headers={'Retry-After': '1'}) from exc
                stats.skipped_locked += 1
                return stats
            # A 的上下文已经回滚并释放全部锁，才允许等待和重新扫描。
            time.sleep(RETRY_DELAYS[attempt])
    stats.db_deleted = int(deleted)
    stats.skipped_sessions = int(not deleted)
    if deleted or cutoff is None:
        _try_own_purge(sid, stats)
    return stats


def _consume_purges(batch_size, exclude, stats):
    # 两种状态轮流分配名额；轮内不重复，轮间按已提交 attempts 轮转失败清单。
    empty = set()
    for index in range(batch_size):
        status = ('pending', 'failed')[index % 2]
        if status in empty:
            status = 'failed' if status == 'pending' else 'pending'
        try:
            result = _process_one_purge(status=status, exclude=exclude)
            if result is None:
                empty.add(status)
                status = 'failed' if status == 'pending' else 'pending'
                if status in empty:
                    break
                result = _process_one_purge(status=status, exclude=exclude)
            if result is None:
                empty.add(status)
                break
            sid, outcome = result
            exclude.add(sid)
            setattr(stats, 'purges_' + outcome, getattr(stats, 'purges_' + outcome) + 1)
        except Exception:
            # 连接断开时无法知道领取了哪行；本轮停止消费，防止立即反复处理该行。
            stats.errors += 1
            logger.exception('补清批次无法提交，等待下轮')
            break


def _prune_completed_purges(*, batch_size=100, now=None):
    with SessionLocal() as db, db.begin():
        _set_timeouts(db)
        if db.scalar(select(SessionPurge.session_id).where(SessionPurge.status == 'done',
                                                          SessionPurge.completed_at.is_(None)).limit(1)):
            logger.error('发现 done 清单没有 completed_at，保留记录供核查')
        cutoff = as_utc(now) - timedelta(days=7) if now is not None else db.scalar(select(db_now())) - timedelta(days=7)
        result = db.execute(text('''WITH candidates AS (
            SELECT session_id FROM session_purges
            WHERE status = 'done' AND completed_at < :cutoff
            ORDER BY completed_at, session_id FOR UPDATE SKIP LOCKED LIMIT :batch_size
        ) DELETE FROM session_purges AS p USING candidates AS c WHERE p.session_id = c.session_id'''),
                            {'cutoff': cutoff, 'batch_size': batch_size})
        count = result.rowcount
    return count


def cleanup_expired_sessions(*, now: datetime | None = None, batch_size: int = 100):
    cutoff = as_utc(now) if now is not None else utc_now()
    if batch_size < 1:
        raise ValueError('batch_size 必须为正数')
    stats, processed = CleanupStats(), set()
    with SessionLocal() as scan:
        candidates = scan.execute(select(ChatSession.id, ChatSession.user_id)
                                  .where(ChatSession.expires_at <= cutoff)
                                  .order_by(ChatSession.expires_at, ChatSession.id).limit(batch_size)).all()
    for sid, uid in candidates:
        try:
            stats.add(delete_session_with_purge(sid, uid, cutoff=cutoff))
        except Exception:
            stats.errors += 1
            logger.exception('过期会话删除失败 session=%s', sid)
        processed.add(sid)
    _consume_purges(batch_size, processed, stats)
    try:
        stats.pruned = _prune_completed_purges(batch_size=batch_size, now=now)
    except Exception:
        stats.errors += 1
        logger.exception('已完成清单回收失败')
    return stats
