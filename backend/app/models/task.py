"""用户提问任务及任务内按序保存的事件。"""
import uuid

from sqlalchemy import Column, String, Text, Integer, ForeignKey, Index, UniqueConstraint, CheckConstraint
from sqlalchemy.dialects.postgresql import UUID, JSONB

from core.database import Base
from core.time_utils import UTCDateTime, utc_now, db_now


class Task(Base):
    __tablename__ = "tasks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    task_type = Column(String(16), nullable=False)
    turn_id = Column(UUID(as_uuid=True), nullable=False)
    status = Column(String(16), nullable=False)
    input_payload = Column(JSONB, nullable=False)
    attempt = Column(Integer, nullable=False, server_default="0")
    interrupted_count = Column(Integer, nullable=False, server_default="0")
    # 执行器在事务中先加 1 再分配；0 表示尚无事件，第一条事件序号为 1。
    next_event_seq = Column(Integer, nullable=False, server_default="0")
    owner_id = Column(String(64))
    lease_until = Column(UTCDateTime())
    fencing_token = Column(Integer, nullable=False, server_default="0")
    cancel_requested_at = Column(UTCDateTime())
    error_code = Column(String(64))
    error_message = Column(Text)
    graph_version = Column(String(32))
    final_checkpoint_id = Column(String(64))
    # 指向同任务 task_completed 事件的 intent_id。
    delivered_event_id = Column(UUID(as_uuid=True))
    created_at = Column(UTCDateTime(), nullable=False, server_default=db_now())
    started_at = Column(UTCDateTime())
    finished_at = Column(UTCDateTime())
    updated_at = Column(UTCDateTime(), nullable=False, server_default=db_now(), onupdate=utc_now)

    __table_args__ = (
        UniqueConstraint("session_id", "turn_id", name="uq_tasks_session_turn"),
        CheckConstraint("task_type IN ('chat', 'research')", name="ck_tasks_type"),
        CheckConstraint("status IN ('queued', 'running', 'completed', 'failed', 'cancelled')", name="ck_tasks_status"),
        CheckConstraint("next_event_seq >= 0", name="ck_tasks_event_seq"),
        CheckConstraint("attempt >= 0", name="ck_tasks_attempt"),
        CheckConstraint("interrupted_count >= 0", name="ck_tasks_interrupted_count"),
        CheckConstraint("fencing_token >= 0", name="ck_tasks_fencing_token"),
        Index("ix_tasks_status_lease", "status", "lease_until"),
        Index("ix_tasks_user_status", "user_id", "status"),
    )


class TaskEvent(Base):
    __tablename__ = "task_events"

    task_id = Column(UUID(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), primary_key=True)
    seq = Column(Integer, primary_key=True)
    intent_id = Column(UUID(as_uuid=True), nullable=False)
    event_type = Column(String(64), nullable=False)
    item_id = Column(String(128))
    parent_item_id = Column(String(128))
    item_type = Column(String(64))
    attempt = Column(Integer, nullable=False, server_default="1")
    payload = Column(JSONB, nullable=False)
    created_at = Column(UTCDateTime(), nullable=False, server_default=db_now())

    __table_args__ = (
        UniqueConstraint("task_id", "intent_id", name="uq_task_events_task_intent"),
        CheckConstraint("seq >= 1", name="ck_task_events_seq"),
        CheckConstraint("attempt >= 1", name="ck_task_events_attempt"),
    )
