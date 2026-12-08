"""任务租约与事件账本；任务行锁同时保护执行权和连续事件序号。"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from core.time_utils import as_utc, db_now, utc_now

logger = logging.getLogger(__name__)
DEFAULT_LEASE_SECONDS = 60
EVENT_PERSIST_RETRIES = 3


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


def make_research_event(raw_event: Dict[str, Any], *, task_id: str, seq: int,
                        intent_id: str) -> ResearchEventEnvelope:
    """把图产生的业务观察转换为唯一的对外协议；不解析旧 SSE 格式。"""
    raw = dict(raw_event)
    event_type = raw.pop("type")
    raw.pop("timestamp", None)
    raw.pop("task_id", None)
    node = raw.get("node")
    iteration = int(raw.get("iteration", 0) or 0)
    root = f"task:{task_id}"
    node_id = f"node:{node}:round:{iteration}" if node else root
    item_id, parent, item_type = node_id, root if node else None, "node" if node else "task"
    content = raw.get("content")
    detail = content if isinstance(content, dict) else {}
    if event_type in {"research_step", "phase_skipped", "outline", "outline_revision"} and node:
        item_id, parent, item_type = f"phase:{node}:round:{iteration}", node_id, "phase"
    elif event_type in {"section_content", "source_recovery"} and detail.get("section_id"):
        item_id, parent, item_type = f"section:{detail['section_id']}", node_id, "section"
    elif event_type == "report_draft" and node:
        item_id, parent, item_type = f"report:{node}:{iteration}", node_id, "report"
    elif event_type == "research_progress" and detail.get("document_id"):
        item_id, parent, item_type = f"page:{detail['document_id']}", node_id, "webpage"
    return ResearchEventEnvelope(
        task_id=str(task_id), seq=seq, intent_id=str(intent_id), event_type=event_type,
        item_id=item_id, parent_item_id=parent, item_type=item_type,
        attempt=max(1, int(raw.get("attempt", 1) or 1)), payload=raw,
        created_at=utc_now().isoformat(),
    )


def validate_task_lease(db, task, lease):
    """调用方先锁 Task；等待行锁后才读取数据库时钟，不使用请求开始时间。"""
    now = as_utc(db.scalar(select(db_now())))
    if (task is None or str(task.id) != str(lease.task_id)
            or str(task.session_id) != str(lease.session_id)
            or str(task.user_id) != str(lease.user_id)
            or task.owner_id != lease.owner_id or task.fencing_token != lease.fencing_token
            or task.status != "running" or not task.lease_until or as_utc(task.lease_until) <= now):
        raise TaskLeaseLost("任务执行权已失效，拒绝写入")
    return now


def lock_task(db, task_id):
    from models.task import Task
    return db.execute(select(Task).where(Task.id == uuid.UUID(str(task_id)))
                      .execution_options(populate_existing=True).with_for_update()).scalar_one_or_none()


def acquire_task_lease(*, session_id: str, user_id: str, task_id: Optional[str] = None,
                       turn_id: Optional[str] = None, owner_id: Optional[str] = None,
                       lease_seconds: int = DEFAULT_LEASE_SECONDS) -> TaskLease:
    from core.database import SessionLocal
    from core.ownership import require_owned_session
    from models.chat import ChatMessage
    from models.task import Task

    sid, uid = uuid.UUID(str(session_id)), uuid.UUID(str(user_id))
    owner_id = owner_id or str(uuid.uuid4())
    with SessionLocal() as db:
        require_owned_session(db, sid, uid)
        if task_id is None:
            tid = uuid.UUID(str(turn_id))
            # 同轮唯一键解决两个提交者同时建任务；冲突后只读取胜出的任务。
            db.execute(insert(Task).values(id=uuid.uuid4(), session_id=sid, user_id=uid,
                turn_id=tid, task_type="research", status="running")
                .on_conflict_do_nothing(index_elements=["session_id", "turn_id"]))
            task_id = db.scalar(select(Task.id).where(Task.session_id == sid, Task.turn_id == tid))
        task = lock_task(db, task_id)
        if (task is None or task.session_id != sid or task.user_id != uid
                or task.task_type != "research" or (turn_id and str(task.turn_id) != str(turn_id))):
            raise TaskLeaseConflict("任务归属或轮次不匹配")
        now = as_utc(db.scalar(select(db_now())))
        if task.status != "running" or (task.lease_until and as_utc(task.lease_until) > now):
            raise TaskLeaseConflict("任务已结束或仍有有效租约")
        task.owner_id, task.lease_until = owner_id, now + timedelta(seconds=lease_seconds)
        task.fencing_token += 1
        task.started_at = task.started_at or now
        task.updated_at = now
        db.query(ChatMessage).filter(ChatMessage.session_id == sid, ChatMessage.turn_id == task.turn_id,
                                     ChatMessage.role == "user").update({ChatMessage.task_id: task.id})
        lease = TaskLease(str(task.id), str(sid), owner_id, task.fencing_token, task.lease_until, str(uid))
        db.commit()
        return lease


def renew_task_lease(lease: TaskLease, lease_seconds: int = DEFAULT_LEASE_SECONDS) -> bool:
    from core.database import SessionLocal
    try:
        with SessionLocal() as db:
            task = lock_task(db, lease.task_id)
            now = validate_task_lease(db, task, lease)
            task.lease_until, task.updated_at = now + timedelta(seconds=lease_seconds), now
            db.commit()
        return True
    except Exception:
        logger.exception("任务续租失败: task=%s", lease.task_id)
        return False


def release_task_lease(lease: TaskLease, status: str, *, error_code=None, error_message=None) -> bool:
    from core.database import SessionLocal
    if status not in {"running", "completed", "failed", "cancelled"}:
        raise ValueError("非法任务收尾状态")
    with SessionLocal() as db:
        task = lock_task(db, lease.task_id)
        if (task is None or task.owner_id != lease.owner_id or task.fencing_token != lease.fencing_token
                or str(task.session_id) != lease.session_id or str(task.user_id) != lease.user_id):
            return False
        now = as_utc(db.scalar(select(db_now())))
        if task.status == "running" and status != "running" and (
                not task.lease_until or as_utc(task.lease_until) <= now):
            return False  # 过期执行者只能释放，不能再写任务终态。
        # 交付已提交时，finally 只能释放执行权，不能回退 completed。
        if task.status == "running":
            task.status = status
            task.error_code, task.error_message = error_code, error_message
            if status != "running":
                task.finished_at = now
        task.owner_id, task.lease_until, task.updated_at = None, now, now
        db.commit()
        return True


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

    def _record_in_session(self, db, raw_event, intent_id):
        from models.task import TaskEvent
        task = lock_task(db, self.task_id)
        validate_task_lease(db, task, self.lease)
        event = make_research_event(raw_event, task_id=self.task_id, seq=1, intent_id=intent_id)
        existing = db.query(TaskEvent).filter(TaskEvent.task_id == task.id,
                                             TaskEvent.intent_id == uuid.UUID(intent_id)).first()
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

    def record(self, raw_event):
        intent_id = str(uuid.uuid4())
        if not self.persist:
            self._seq += 1
            return make_research_event(raw_event, task_id=self.task_id, seq=self._seq, intent_id=intent_id)
        from core.database import SessionLocal
        last_error = None
        for attempt in range(EVENT_PERSIST_RETRIES):
            with SessionLocal() as db:
                try:
                    event = self._record_in_session(db, raw_event, intent_id)
                    db.commit()
                    return event
                except TaskLeaseLost:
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
