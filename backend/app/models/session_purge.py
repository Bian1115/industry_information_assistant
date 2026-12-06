"""会话删除后仍需保留的清理清单，由后续清理执行器消费。"""
from sqlalchemy import Column, String, Text, Integer, CheckConstraint
from sqlalchemy.dialects.postgresql import UUID, ARRAY

from core.database import Base
from core.time_utils import UTCDateTime, utc_now, db_now


class SessionPurge(Base):
    __tablename__ = "session_purges"

    # 会话和用户可能已经不存在，清单不能通过外键随它们删除。
    session_id = Column(UUID(as_uuid=True), primary_key=True)
    user_id = Column(UUID(as_uuid=True), nullable=False)
    task_ids = Column(ARRAY(UUID(as_uuid=True)), nullable=False)
    status = Column(String(16), nullable=False)
    attempts = Column(Integer, nullable=False, server_default="0")
    last_error = Column(Text)
    created_at = Column(UTCDateTime(), nullable=False, server_default=db_now())
    completed_at = Column(UTCDateTime())

    __table_args__ = (
        CheckConstraint("status IN ('pending', 'done', 'failed')", name="ck_session_purges_status"),
        CheckConstraint("attempts >= 0", name="ck_session_purges_attempts"),
    )
