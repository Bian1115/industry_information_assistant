"""每个后端进程一个执行器；两类任务分别预留槽位并通过 PostgreSQL 领取。"""
from __future__ import annotations

import asyncio
import logging
import os
import socket
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID
from sqlalchemy import select, or_, and_

from core.time_utils import as_utc, db_now, utc_now
from sqlalchemy.exc import DBAPIError, TimeoutError as DatabaseTimeoutError
from models.task import Task
from service.config import ServiceConfig
from service.research_events import (TaskLease, TaskLeaseLost, ResearchEventRecorder, task_event,
    validate_task_lease, renew_task_lease, release_task_lease, finish_task, terminal_in_session)
from service.research_control import ResearchCancelledError, ResearchCancellationToken, cancellation_context
from service.任务执行上下文 import TaskExecution, bind_execution, database_work

logger = logging.getLogger(__name__)
POLL_SECONDS = 1.0
RENEW_SECONDS = 10.0
LEASE_SECONDS = 60
CONTROL_SECONDS = 0.5
SHUTDOWN_SECONDS = 10.0
SHUTDOWN_DRAIN_SECONDS = 10.0
RENEW_SAFETY_SECONDS = 15.0


@dataclass(frozen=True)
class ClaimedTask:
    id: str
    session_id: str
    user_id: str
    turn_id: str
    task_type: str
    input_payload: dict
    attempt: int
    lease: TaskLease


def claim_next_task(task_type, owner_id, *, max_interruptions=3, lease_seconds=LEASE_SECONDS):
    """事务先跳过其他领取者持锁的行，再原子写入本次执行身份。"""
    from core.database import SessionLocal
    if task_type not in {'chat', 'research'} or not owner_id or len(owner_id) > 64:
        raise ValueError('任务类型或 owner_id 不合法')
    with SessionLocal() as db:
        task = db.scalar(select(Task).where(Task.task_type == task_type, or_(
            Task.status == 'queued', and_(Task.status == 'running',
                Task.lease_until <= db_now())))
            .order_by(Task.created_at, Task.id).with_for_update(skip_locked=True).limit(1))
        if task is None:
            return None
        now = as_utc(db.scalar(select(db_now())))
        if task.status == 'running':
            task.interrupted_count += 1
        task.attempt += 1
        task.status, task.owner_id = 'running', owner_id
        task.fencing_token += 1
        task.lease_until = now + timedelta(seconds=lease_seconds)
        task.started_at = task.started_at or now
        task.updated_at = now
        lease = TaskLease(str(task.id), str(task.session_id), owner_id,
                          task.fencing_token, task.lease_until, str(task.user_id))
        if task.interrupted_count >= max_interruptions:
            recorder = ResearchEventRecorder(task_id=lease.task_id, session_id=lease.session_id,
                user_id=lease.user_id, lease=lease)
            db.flush()
            terminal_in_session(db, task, recorder, reason='多次中断', error_code='max_interruptions')
            db.commit()
            return None
        db.flush()
        claimed = ClaimedTask(str(task.id), str(task.session_id), str(task.user_id), str(task.turn_id),
                              task.task_type, task.input_payload, task.attempt, lease)
        db.commit()
        logger.info('领取 task=%s owner=%s token=%s attempt=%s type=%s', claimed.id,
                    owner_id, lease.fencing_token, claimed.attempt, task_type)
        return claimed


def _check_schema():
    from core.database import SessionLocal
    with SessionLocal() as db:
        db.execute(select(Task.id, Task.input_payload, Task.attempt, Task.interrupted_count).limit(0))


def _task_was_deleted(task_id):
    """独立只读查询；令牌变更、到期或查询失败都不能证明任务行已删除。"""
    from core.database import SessionLocal
    with SessionLocal() as db:
        return db.scalar(select(Task.id).where(Task.id == UUID(task_id))) is None


class TaskExecutor:
    def __init__(self, checkpointer, *, handlers=None):
        self.checkpointer = checkpointer
        self.handlers = handlers or {}
        self.owner_id = None  # start 在实际 worker 进程内计算，不能由父进程预加载。
        self._loops = []
        self._active = {}
        self._deleted_logged = set()
        self._stopping = asyncio.Event()

    async def _log_lease_lost(self, execution):
        key = (execution.lease.task_id, execution.lease.fencing_token, execution.attempt)
        if key in self._deleted_logged:
            return True
        try:
            deleted = await database_work(_task_was_deleted, execution.lease.task_id)
        except Exception:
            logger.warning('失权日志查询失败，无法确认任务已删除 task=%s', execution.lease.task_id, exc_info=True)
            return False
        if deleted:
            # 控制协程与工作协程可能同时完成只读查询，返回后再次去重。
            if key not in self._deleted_logged:
                self._deleted_logged.add(key)
                logger.info('任务已删除，正常停止 task=%s', execution.lease.task_id)
            return True
        logger.warning('任务失去执行权，任务行仍存在 task=%s', execution.lease.task_id)
        return False

    async def start(self):
        if self._loops:
            raise RuntimeError('执行器已启动')
        config = ServiceConfig.get_task_config()
        self.owner_id = f'{socket.gethostname()}-{os.getpid()}'
        if len(self.owner_id) > 64:
            raise ValueError('hostname-pid 超过 owner_id 的 64 字符限制')
        self.max_interruptions = config['TASK_MAX_INTERRUPTIONS']
        self.limits = {'research': config['TASK_MAX_CONCURRENT_RESEARCH'],
                       'chat': config['TASK_MAX_CONCURRENT_CHAT']}
        await database_work(_check_schema)
        self._stopping.clear()
        # 每个槽位自身领取并等待执行真正结束；research 不占 chat 的槽位。
        self._loops = [asyncio.create_task(self._slot(kind), name=f'task-executor:{kind}:{n}')
                       for kind, limit in self.limits.items() for n in range(limit)]

    async def _slot(self, kind):
        while not self._stopping.is_set():
            try:
                task = await database_work(claim_next_task, kind, self.owner_id, max_interruptions=self.max_interruptions)
                if task:
                    execution = TaskExecution(task.lease, task.attempt,
                        token=ResearchCancellationToken(task.id, task.session_id))
                    work = asyncio.create_task(self.run_claimed_task(task, execution))
                    self._active[work] = execution
                    try:
                        if self._stopping.is_set():
                            execution.stop('shutdown')
                        await work
                    finally:
                        self._active.pop(work, None)
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception('后台任务领取/执行失败 type=%s', kind)
            try:
                await asyncio.wait_for(self._stopping.wait(), POLL_SECONDS)
            except asyncio.TimeoutError:
                pass

    async def _watch(self, execution, work):
        loop = asyncio.get_running_loop()
        last_renew = loop.time()
        deadline = last_renew + (as_utc(execution.lease.lease_until) - utc_now()).total_seconds()
        while not work.done() and execution.stop_reason is None:
            await asyncio.sleep(CONTROL_SECONDS)
            if work.done() or execution.stop_reason is not None:
                return
            try:
                await execution.refresh()
                if execution.stop_reason is not None:
                    return
                now = loop.time()
                if now - last_renew >= RENEW_SECONDS or deadline - now <= RENEW_SAFETY_SECONDS:
                    # 从发起时间计算安全期限，避免请求耗时延长本地认可的租约。
                    if not await database_work(renew_task_lease, execution.lease, LEASE_SECONDS):
                        raise TaskLeaseLost('数据库中的执行身份已失效')
                    deadline, last_renew = now + LEASE_SECONDS, now
            except ResearchCancelledError:
                if execution.stop_reason == 'cancelled':
                    work.cancel()
                return
            except (DBAPIError, DatabaseTimeoutError):
                if execution.stop_reason is not None:
                    return
                logger.warning('续租暂时失败，等待重试 task=%s', execution.lease.task_id, exc_info=True)
                if deadline - loop.time() <= RENEW_SAFETY_SECONDS:
                    execution.stop('lost')
                    work.cancel()
                    return
            except Exception as exc:
                if isinstance(exc, TaskLeaseLost):
                    await self._log_lease_lost(execution)
                # stop() 可在数据库 await 期间设置 shutdown，不能把自身停止升级为失权。
                if execution.stop_reason is None:
                    execution.stop('lost')
                if execution.stop_reason == 'lost':
                    work.cancel()
                return

    async def _execute(self, task, execution):
        await execution.refresh()
        if task.attempt > 1:
            recorder = ResearchEventRecorder(task_id=task.id, session_id=task.session_id,
                user_id=task.user_id, lease=task.lease)
            from uuid import uuid5
            await database_work(recorder.record, task_event(task.id, task.attempt, 'retrying',
                from_attempt=task.attempt - 1, to_attempt=task.attempt),
                str(uuid5(UUID(task.id), f'retrying:{task.attempt}')))
        if task.task_type in self.handlers:
            return await self.handlers[task.task_type](task, execution)
        if task.task_type == 'research':
            from service.deep_research_v2.service import DeepResearchV2Service
            stream = DeepResearchV2Service(self.checkpointer).execute_leased(task, execution)
            try:
                async for _ in stream:
                    execution.check()
            finally:
                await stream.aclose()
        else:
            from service.聊天任务执行 import execute_chat_task
            await execute_chat_task(task, execution)

    async def run_claimed_task(self, task, execution):
        failure = None
        with bind_execution(execution), cancellation_context(execution.token):
            work = asyncio.create_task(self._execute(task, execution))
            monitor = asyncio.create_task(self._watch(execution, work))
            try:
                await work
            except ResearchCancelledError as exc:
                # 并行阶段也会用本地令牌停止同伴；用户取消只能由数据库标记确认。
                failure = getattr(execution.token, 'failure', None) or exc
            except asyncio.CancelledError:
                if execution.stop_reason is None:
                    execution.stop('shutdown')
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
            except TaskLeaseLost:
                await self._log_lease_lost(execution)
                if execution.stop_reason != 'shutdown':
                    execution.stop('lost')
            except Exception as exc:
                failure = exc
                logger.exception('任务执行失败 task=%s', task.id)
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
                await execution.close()
                try:
                    if execution.stop_reason == 'shutdown':
                        await database_work(release_task_lease, task.lease)
                    elif execution.stop_reason != 'lost' and (failure is not None or execution.stop_reason == 'cancelled'):
                        from service.deep_research_v2.stage_runtime import StageBudgetExceeded
                        from service.deep_research_v2.service import ResearchStateInterruptedError
                        failure = getattr(execution.token, 'failure', None) or failure
                        if isinstance(failure, StageBudgetExceeded):
                            code = 'research_budget_exceeded'
                        elif isinstance(failure, ResearchStateInterruptedError):
                            code = 'research_interrupted'
                        else:
                            code = 'task_execution_failed' if isinstance(failure, ResearchCancelledError) else getattr(failure, 'code', 'task_execution_failed')
                        # finish_task 在持 Task 行锁后读取 cancel_requested_at，决定 failed/cancelled。
                        await database_work(finish_task, task.lease,
                            reason=(str(failure) if failure else '任务内部停止')[:4000], error_code=code)
                except Exception as exc:
                    execution.stop('lost')
                    if not (isinstance(exc, TaskLeaseLost) and await self._log_lease_lost(execution)):
                        logger.exception('任务收尾失去执行权 task=%s', task.id)
                finally:
                    self._deleted_logged.discard((task.id, task.lease.fencing_token, task.attempt))

    async def stop(self):
        self._stopping.set()
        if not self._loops:
            return
        _, pending = await asyncio.wait(self._loops, timeout=SHUTDOWN_SECONDS)
        if pending:
            for work, execution in list(self._active.items()):
                execution.stop('shutdown')
                work.cancel()
            # 不取消槽位的领取线程；它返回后也必须释放刚领取的租约。
        done, pending = await asyncio.wait(self._loops, timeout=SHUTDOWN_DRAIN_SECONDS)
        for loop_task in done:
            if not loop_task.cancelled():
                loop_task.exception()
        if pending:
            # 不再次 cancel/gather：工作线程可能无法被取消。锁存停写，租约靠过期恢复。
            for execution in list(self._active.values()):
                execution.stop('lost')
            for loop_task in pending:
                loop_task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            logger.error('停机回收超时，放弃等待 %s 个槽位；租约将过期恢复', len(pending))
        self._loops.clear()
