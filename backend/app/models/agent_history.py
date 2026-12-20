"""智能体独立工作历史；原文追加保存，摘要只更新模型视图。"""

import uuid

from sqlalchemy import Column, String, Text, DateTime, BigInteger, Integer, ForeignKey, Index, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID, JSONB

from core.database import Base
from core.time_utils import db_now


class AgentContext(Base):
    __tablename__ = "agent_contexts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # 数据库把智能体上下文归属到任务；任务删除时级联删除上下文。
    task_id = Column(UUID(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False)
    agent_name = Column(String(64), nullable=False)
    context_key = Column(String(128), nullable=False, server_default="main")
    next_seq = Column(BigInteger, nullable=False, server_default="0")
    summary = Column(Text, nullable=False, server_default="")
    summary_version = Column(Integer, nullable=False, server_default="0")
    covered_seq = Column(BigInteger, nullable=False, server_default="0")
    summary_metadata = Column(JSONB, nullable=False, server_default="{}")
    offloaded_source_ids = Column(JSONB, nullable=False, server_default="[]")
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=db_now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=db_now())

    __table_args__ = (UniqueConstraint("task_id", "agent_name", "context_key", name="uq_agent_context_task"),)


class AgentMessage(Base):
    __tablename__ = "agent_messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    context_id = Column(UUID(as_uuid=True), ForeignKey("agent_contexts.id", ondelete="CASCADE"), nullable=False)
    task_id = Column(UUID(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True)
    seq = Column(BigInteger, nullable=False)
    kind = Column(String(32), nullable=False)
    call_id = Column(UUID(as_uuid=True), nullable=False)
    invocation_id = Column(UUID(as_uuid=True), nullable=False)
    node = Column(String(64), nullable=False)
    payload = Column(JSONB, nullable=False)
    content_hash = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=db_now())

    __table_args__ = (
        UniqueConstraint("context_id", "seq", name="uq_agent_message_seq"),
        Index("ix_agent_messages_task_call_kind", "task_id", "call_id", "kind"),
    )
