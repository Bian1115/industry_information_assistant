# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""聊天相关模型"""
import uuid
from sqlalchemy import (
    Column,
    String,
    Text,
    ForeignKey,
    Integer,
    Index,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship

from core.database import Base
from core.time_utils import UTCDateTime, session_expiry_time, utc_now


class ChatSession(Base):
    """聊天会话模型"""
    __tablename__ = "chat_sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"))
    title = Column(String(255), default="新对话")
    session_type = Column(String(50), default="chat")  # chat, deepsearch
    # 摘要与标题更新不会续期；只有新消息写入会刷新此时间。
    expires_at = Column(UTCDateTime(), nullable=False, default=session_expiry_time, index=True)
    # LLM 语义摘要是可重建的会话派生状态；原始消息仍以 chat_messages 为准。
    semantic_context_summary = Column(JSONB)
    semantic_context_version = Column(Integer, nullable=False, default=0)
    semantic_context_last_message_id = Column(UUID(as_uuid=True), nullable=True)
    semantic_context_model = Column(String(64), nullable=True)
    semantic_context_status = Column(String(20), nullable=False, default="empty")
    semantic_context_last_error = Column(Text, nullable=True)
    semantic_context_updated_at = Column(UTCDateTime(), nullable=True)
    created_at = Column(UTCDateTime(), default=utc_now)
    updated_at = Column(UTCDateTime(), default=utc_now, onupdate=utc_now)

    # 关系
    user = relationship("User", back_populates="sessions")
    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    """聊天消息模型"""
    __tablename__ = "chat_messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("chat_sessions.id", ondelete="CASCADE"))
    # 同一轮问答共用一个 turn_id。旧数据允许为空；新聊天请求必须提供。
    turn_id = Column(UUID(as_uuid=True), nullable=True)
    execution_mode = Column(String(16), nullable=False, default="chat")
    run_id = Column(String(64), nullable=True)
    research_status = Column(String(16), nullable=True)
    role = Column(String(20), nullable=False)  # user, assistant, system
    content = Column(Text, nullable=False)
    thinking = Column(Text)  # 思考过程
    references_data = Column(JSONB)  # 引用的文档
    image_results = Column(JSONB)  # 图片搜索结果
    created_at = Column(UTCDateTime(), default=utc_now)

    # 关系
    session = relationship("ChatSession", back_populates="messages")

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "turn_id",
            "role",
            name="uq_chat_messages_session_turn_role",
        ),
        Index("ix_chat_messages_session_created", "session_id", "created_at"),
        Index("ix_chat_messages_run_id", "run_id"),
    )


class MemoryJob(Base):
    """会话摘要任务；表名及闲置字段在阶段 2 统一迁移。"""

    __tablename__ = "memory_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    operation_type = Column(String(20), nullable=False)  # semantic_context
    provider = Column(String(32), nullable=False, default="native")
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    session_id = Column(
        UUID(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=True,
    )
    memory_id = Column(
        UUID(as_uuid=True),
        nullable=True,
    )
    payload = Column(JSONB, nullable=False, default=dict)
    idempotency_key = Column(String(255), nullable=False)
    status = Column(String(20), nullable=False, default="pending")
    attempts = Column(Integer, nullable=False, default=0)
    next_attempt_at = Column(UTCDateTime(), nullable=False, default=utc_now)
    locked_at = Column(UTCDateTime())
    last_error = Column(Text)
    created_at = Column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at = Column(UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now)

    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_memory_jobs_idempotency_key"),
        Index("ix_memory_jobs_status_next_attempt", "status", "next_attempt_at"),
        Index(
            "uq_memory_jobs_active_add_session",
            "session_id",
            unique=True,
            postgresql_where=text(
                "operation_type = 'add' AND status IN ('pending', 'running', 'retry')"
            ),
        ),
        Index(
            "uq_memory_jobs_active_semantic_context_session",
            "session_id",
            unique=True,
            postgresql_where=text(
                "operation_type = 'semantic_context' "
                "AND status IN ('pending', 'running', 'retry')"
            ),
        ),
    )
