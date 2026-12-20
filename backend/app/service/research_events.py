"""任务租约与事件账本；任务行锁同时保护执行权和连续事件序号。"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from typing import Any, Dict, Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from core.time_utils import as_utc, db_now, utc_now

logger = logging.getLogger(__name__)
DEFAULT_LEASE_SECONDS = 60
EVENT_PERSIST_RETRIES = 3
ITEM_ID_MAX_LENGTH = 128


class ResearchEventPersistenceError(RuntimeError):
    pass


class TaskLeaseConflict(RuntimeError):
    pass


class TaskLeaseLost(RuntimeError):
    pass


@dataclass(frozen=True)
class TaskLease:
    task_id: str
    session_id: str
    owner_id: str
    fencing_token: int
    lease_until: datetime
    user_id: Optional[str] = None


class ResearchEventEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    seq: int = Field(ge=1)
    intent_id: str
    event_type: str
    item_id: Optional[str] = None
    parent_item_id: Optional[str] = None
    item_type: Optional[str] = None
    attempt: int = Field(ge=1)
    payload: Dict[str, Any]
    created_at: str

    def to_wire(self) -> Dict[str, Any]:
        return self.model_dump()


def make_item_id(item_type, *identity):
    """分开编码身份字段，避免键含冒号时与其他字段组合得到相同编号。"""
    data = json.dumps((item_type, *identity), separators=(",", ":"))
    digest = sha256(data.encode("ascii")).hexdigest()
    prefix = item_type[:ITEM_ID_MAX_LENGTH - len(digest) - 1]
    return f"{prefix}:{digest}"


def node_item_id(task_id, stage_key):
    return make_item_id("node", str(task_id), stage_key)


def task_event(task_id, attempt, event_type, **payload):
    return {
        "type": event_type, "item_id": f"task:{task_id}", "parent_item_id": None,
        "item_type": "task", "attempt": attempt,
        "payload": {**payload, "task_attempt": attempt},
    }


def make_research_event(raw_event: Dict[str, Any], *, task_id: str, seq: int,
                        intent_id: str, strict: bool | None = None) -> ResearchEventEnvelope:
    """校验发送方声明的显示对象，运行时仅对缺失对象字段做任务级回退。"""
    event_type = raw_event["type"]
    attempt, payload = raw_event["attempt"], raw_event["payload"]
    missing = [key for key in ("item_id", "item_type") if not raw_event.get(key)]
    if "parent_item_id" not in raw_event:
        missing.append("parent_item_id")
    if missing:
        message = f"事件 {event_type} 缺少对象字段 {missing}，task={task_id}"
        strict = "PYTEST_CURRENT_TEST" in os.environ if strict is None else strict
        if strict:
            raise ResearchEventPersistenceError(message)
        logger.error(message)
        raw_event = task_event(task_id, attempt, event_type, **payload)
    item_id, parent, item_type = (raw_event[key] for key in ("item_id", "parent_item_id", "item_type"))
    event = ResearchEventEnvelope(
        task_id=str(task_id), seq=seq, intent_id=str(intent_id), event_type=event_type,
        item_id=item_id, parent_item_id=parent, item_type=item_type, attempt=attempt,
        payload=payload, created_at=utc_now().isoformat(),
    )
    for field, value in (("item_id", event.item_id), ("parent_item_id", event.parent_item_id),
                         ("next_item_id", event.payload.get("next_item_id"))):
        if isinstance(value, str) and len(value) > ITEM_ID_MAX_LENGTH:
            raise ResearchEventPersistenceError(
                f"事件 {event_type} 的 {field} 为 {len(value)} 字符，超过 {ITEM_ID_MAX_LENGTH} 字符上限"
            )
    return event


def validate_task_lease(db, task, lease):
    """调用方先锁 Task；等待行锁后才读取数据库时钟，不使用请求开始时间。"""
    from service.任务执行上下文 import check_execution
    execution = check_execution(lease.task_id, lease.fencing_token)
    if execution is not None:
        from service.任务执行上下文 import register_transaction
        register_transaction(db, execution)
    now = as_utc(db.scalar(select(db_now())))
    if (task is None or str(task.id) != str(lease.task_id)
            or str(task.session_id) != str(lease.session_id)
            or str(task.user_id) != str(lease.user_id)
            or task.fencing_token != lease.fencing_token
            or task.status != "running"):
        raise TaskLeaseLost("任务执行权已失效，拒绝写入")
    return now


def lock_task(db, task_id):
    from models.task import Task
    # 短写事务不能无限等待；续租的瞬时连接/锁异常由执行器限时重试。
    if db.get_bind().dialect.name == 'postgresql':
        db.execute(text("SET LOCAL lock_timeout = '3s'"))
        db.execute(text("SET LOCAL statement_timeout = '5s'"))
    return db.execute(select(Task).where(Task.id == uuid.UUID(str(task_id)))
                      .execution_options(populate_existing=True).with_for_update()).scalar_one_or_none()


def renew_task_lease(lease: TaskLease, lease_seconds: int = DEFAULT_LEASE_SECONDS) -> bool:
    from core.database import SessionLocal
    try:
        with SessionLocal() as db:
            task = lock_task(db, lease.task_id)
            now = validate_task_lease(db, task, lease)
            task.lease_until, task.updated_at = now + timedelta(seconds=lease_seconds), now
            db.commit()
        return True
    except TaskLeaseLost:
        return False


def release_task_lease(lease: TaskLease) -> bool:
    """正常停机把当前任务归还队列，不累计意外中断，不清取消请求。"""
    from core.database import SessionLocal
    from service.任务执行上下文 import check_execution
    check_execution(lease.task_id, lease.fencing_token, shutdown=True)
    with SessionLocal() as db:
        task = lock_task(db, lease.task_id)
        if (task is None or task.fencing_token != lease.fencing_token
                or task.status != "running" or str(task.user_id) != lease.user_id
                or str(task.session_id) != lease.session_id):
            return False
        task.status = "queued"
        task.owner_id = task.lease_until = None
        task.updated_at = as_utc(db.scalar(select(db_now())))
        check_execution(lease.task_id, lease.fencing_token, shutdown=True)
        db.commit()
        return True


def finish_task(lease, *, reason, error_code):
    """失败/取消事件与终态由当前执行器在同一事务内提交。"""
    from core.database import SessionLocal
    with SessionLocal() as db:
        task = lock_task(db, lease.task_id)
        validate_task_lease(db, task, lease)
        cancelled = task.cancel_requested_at is not None
        if cancelled:
            reason, error_code = '已取消', 'cancelled'
        recorder = ResearchEventRecorder(task_id=lease.task_id, session_id=lease.session_id,
            user_id=lease.user_id, lease=lease)
        terminal_in_session(db, task, recorder, reason=reason, error_code=error_code,
                            cancelled=cancelled)
        db.commit()


def terminal_in_session(db, task, recorder, *, reason, error_code, cancelled=False):
    intent = str(uuid.uuid5(task.id, f'task_failed:{task.attempt}'))
    recorder.record_in_session(db, task_event(task.id, task.attempt, 'task_failed',
        reason=reason, message=reason, error_code=error_code), intent)
    validate_task_lease(db, task, recorder.lease)
    task.status = 'cancelled' if cancelled else 'failed'
    task.error_code, task.error_message = error_code, reason
    task.finished_at = task.updated_at = as_utc(db.scalar(select(db_now())))
    task.owner_id = task.lease_until = None


def same_event(existing, expected):
    """校验意图对应的业务内容；检查点的提交位置可随重试变化。"""
    left, right = dict(existing.payload), dict(expected.payload)
    left.pop("persistence", None)
    right.pop("persistence", None)
    return (existing.event_type == expected.event_type and left == right
            and all(getattr(existing, k) == getattr(expected, k)
                    for k in ("item_id", "parent_item_id", "item_type", "attempt")))


class ResearchEventRecorder:
    def __init__(self, *, session_id: str, task_id: str, turn_id=None, user_id=None,
                 persist=True, lease: Optional[TaskLease] = None):
        self.session_id, self.task_id, self.turn_id = session_id, str(task_id), turn_id
        self.user_id, self.persist, self.lease, self._seq = user_id, persist, lease, 0
        if persist and (lease is None or str(lease.task_id) != self.task_id
                        or lease.session_id != str(session_id) or lease.user_id != str(user_id)):
            raise ValueError("持久化事件必须绑定同一任务、会话和用户的租约")

    @staticmethod
    def _from_row(event):
        return ResearchEventEnvelope(task_id=str(event.task_id), seq=event.seq,
            intent_id=str(event.intent_id), event_type=event.event_type, item_id=event.item_id,
            parent_item_id=event.parent_item_id, item_type=event.item_type, attempt=event.attempt,
            payload=event.payload, created_at=as_utc(event.created_at).isoformat())

    def _record_in_session(self, db, raw_event, intent_id, *, progress=False, replay_intent_id=None):
        from models.task import TaskEvent
        task = lock_task(db, self.task_id)
        validate_task_lease(db, task, self.lease)
        if progress:
            from service.research_control import ResearchCancelledError
            from service.任务执行上下文 import check_execution
            execution = check_execution(self.task_id, self.lease.fencing_token, terminal=False)
            if task.cancel_requested_at is not None:
                raise ResearchCancelledError("任务已取消，停止保存进度事件")
            if execution is not None:
                db.info["task_progress"] = True
            if "payload" in raw_event:
                raw_event = {**raw_event, "payload": {**raw_event["payload"], "task_attempt": task.attempt}}
        task_events = db.query(TaskEvent)

        def find_event(identifier):
            return task_events.filter(TaskEvent.task_id == task.id, TaskEvent.intent_id == uuid.UUID(identifier)).first()

        existing = find_event(intent_id)
        if progress and replay_intent_id is not None and existing is None:
            # 首次提交占用回放编号，使后续回放能认出已提交事件。
            # 实时重做已有事件时保留生产者给本次执行分配的编号。
            first = find_event(replay_intent_id)
            if first is None or first.payload.get("task_attempt") == task.attempt:
                intent_id, existing = replay_intent_id, first
        if progress and existing is not None:
            saved_attempt = existing.payload.get("task_attempt")
            if type(saved_attempt) is int and saved_attempt < task.attempt:
                logger.debug("跳过旧执行已提交的进度事件 task=%s intent=%s saved_attempt=%s task_attempt=%s",
                             self.task_id, intent_id, saved_attempt, task.attempt)
                return None
        event = make_research_event(raw_event, task_id=self.task_id, seq=1, intent_id=intent_id)
        if existing:
            saved = self._from_row(existing)
            if not same_event(saved, event):
                raise ResearchEventPersistenceError("意图编号与已保存事件内容冲突")
            return saved
        task.next_event_seq += 1
        task.updated_at = as_utc(db.scalar(select(db_now())))
        event.seq = task.next_event_seq
        row = TaskEvent(task_id=task.id, seq=event.seq, intent_id=uuid.UUID(intent_id),
            event_type=event.event_type, item_id=event.item_id, parent_item_id=event.parent_item_id,
            item_type=event.item_type, attempt=event.attempt, payload=event.payload)
        db.add(row)
        db.flush()
        validate_task_lease(db, task, self.lease)
        return self._from_row(row)

    def record_in_session(self, db, raw_event, intent_id=None):
        if not self.persist:
            return self.record(raw_event)
        return self._record_in_session(db, raw_event, intent_id or str(uuid.uuid4()))

    def record(self, raw_event, intent_id=None, *, progress=False, replay_intent_id=None):
        intent_id = str(intent_id or uuid.uuid4())
        if not self.persist:
            event = make_research_event(raw_event, task_id=self.task_id, seq=self._seq + 1, intent_id=intent_id)
            self._seq += 1
            return event
        from core.database import SessionLocal
        last_error = None
        for attempt in range(EVENT_PERSIST_RETRIES):
            with SessionLocal() as db:
                try:
                    event = self._record_in_session(db, raw_event, intent_id, progress=progress,
                                                    replay_intent_id=replay_intent_id)
                    db.commit()
                    return event
                except (TaskLeaseLost, ResearchEventPersistenceError):
                    db.rollback()
                    raise
                except SQLAlchemyError as exc:
                    db.rollback()
                    last_error = exc
                    if attempt + 1 < EVENT_PERSIST_RETRIES:
                        time.sleep(0.05 * 2 ** attempt)
                except Exception as exc:
                    db.rollback()
                    last_error = exc
                    break
        raise ResearchEventPersistenceError(f"事件未发送: task={self.task_id}, intent={intent_id}") from last_error


def replay_events(events: Iterable[Any]):
    for event in events:
        yield ResearchEventRecorder._from_row(event).to_wire()
