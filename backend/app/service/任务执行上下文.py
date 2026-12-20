"""执行器把一次领取身份传给子协程和工作线程；停止原因一经锁存不可复活。"""
from __future__ import annotations

import asyncio
import threading
import logging
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError, TimeoutError as DatabaseTimeoutError

logger = logging.getLogger(__name__)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

_current = ContextVar('task_execution', default=None)


@dataclass
class TaskExecution:
    lease: object
    attempt: int
    stop_reason: str | None = None
    token: object = None
    trace_pending: int = 0
    trace_dropped: int = 0
    _lock: object = field(default_factory=threading.RLock, repr=False)
    _transactions: set = field(default_factory=set, repr=False)
    _closers: list = field(default_factory=list, repr=False)

    def stop(self, reason):
        # 已确认的失权优先于取消/停机；瞬时数据库错误由监控重试。
        with self._lock:
            if self.stop_reason is None or reason == 'lost':
                self.stop_reason = reason
        if self.token is not None:
            self.token.cancel()

    def check(self, *, terminal=False, shutdown=False):
        from service.research_events import TaskLeaseLost
        from service.research_control import ResearchCancelledError
        if self.stop_reason == 'lost':
            raise TaskLeaseLost('本次执行已失去权限')
        if self.stop_reason == 'shutdown' and not shutdown:
            raise TaskLeaseLost('执行器已停机，禁止任务数据写入')
        if self.stop_reason == 'cancelled' and not terminal:
            raise ResearchCancelledError('已取消')

    @contextmanager
    def transaction(self, db):
        self.check(terminal=True)
        with self._lock:
            self._transactions.add(db)
        try:
            yield
            self.check(terminal=True)
        except BaseException:
            db.rollback()
            raise
        finally:
            with self._lock:
                self._transactions.discard(db)

    def add_closer(self, close):
        self._closers.append(close)

    async def close(self):
        results = await asyncio.gather(*(close() for close in self._closers), return_exceptions=True)
        self._closers.clear()
        return results

    async def refresh(self):
        """执行器/节点边界通过独立短事务读取数据库控制状态。"""
        from core.database import SessionLocal
        from models.task import Task
        from uuid import UUID
        from service.research_events import TaskLeaseLost
        def read():
            with SessionLocal() as db:
                # 控制轮询只读已提交状态；写入者仍在各自事务锁行后比对 token。
                task = db.execute(select(Task.fencing_token, Task.status, Task.cancel_requested_at,
                    Task.session_id, Task.user_id).where(Task.id == UUID(self.lease.task_id))).one_or_none()
                if (task is None or task.fencing_token != self.lease.fencing_token
                        or task.status != 'running' or str(task.session_id) != self.lease.session_id
                        or str(task.user_id) != self.lease.user_id):
                    raise TaskLeaseLost('数据库中的执行身份已失效')
                from core.ownership import require_owned_session
                require_owned_session(db, self.lease.session_id, self.lease.user_id)
                return task.cancel_requested_at is not None
        self.check()
        try:
            cancelled = await database_work(read)
        except (DBAPIError, DatabaseTimeoutError):
            logger.warning('任务控制读取暂时失败，等待重试 task=%s', self.lease.task_id, exc_info=True)
            return False
        except Exception:
            if self.stop_reason is None:
                self.stop('lost')
            raise
        self.check()
        if cancelled:
            self.stop('cancelled')
        self.check()
        return True


def current_execution():
    return _current.get()


def current_task_attempt():
    execution = current_execution()
    return execution.attempt if execution is not None else 1


@contextmanager
def bind_execution(execution):
    marker = _current.set(execution)
    try:
        yield execution
    finally:
        _current.reset(marker)


def check_execution(task_id=None, fencing_token=None, *, terminal=True, shutdown=False):
    execution = current_execution()
    if execution is not None:
        from service.research_events import TaskLeaseLost
        if ((task_id is not None and str(task_id) != execution.lease.task_id)
                or (fencing_token is not None and fencing_token != execution.lease.fencing_token)):
            raise TaskLeaseLost('执行上下文与写入身份不一致')
        execution.check(terminal=terminal, shutdown=shutdown)
    return execution


async def database_work(fn, *args, **kwargs):
    """取消协程时仍等待短工作线程退出，避免归还槽位后遗留写事务。"""
    work = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await asyncio.gather(work, return_exceptions=True)
        raise


def register_transaction(db, execution):
    """所有同步任务写事务在 commit 前检查共享的停止标记。"""
    db.info['task_execution'] = execution
    with execution._lock:
        execution._transactions.add(db)


from sqlalchemy import event
from sqlalchemy.orm import Session


@event.listens_for(Session, 'before_commit')
def _before_commit(db):
    execution = db.info.get('task_execution')
    if execution is not None:
        execution.check(terminal=not db.info.get('task_progress'))


@event.listens_for(Session, 'after_transaction_end')
def _after_transaction(db, transaction):
    if transaction.parent is None:
        db.info.pop('task_progress', None)
        execution = db.info.pop('task_execution', None)
        if execution is not None:
            with execution._lock:
                execution._transactions.discard(db)
