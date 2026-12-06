"""独立于图节点提交的研究消耗；不保存提示词或证据正文。"""
from sqlalchemy import CheckConstraint, Column, Float, ForeignKey, Index, Integer, String
from sqlalchemy.dialects.postgresql import JSONB, UUID
from core.database import Base
from core.time_utils import UTCDateTime, utc_now, db_now


class ResearchBudget(Base):
    __tablename__ = "research_budgets"
    task_id = Column(UUID(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), primary_key=True)
    policy = Column(JSONB, nullable=False)
    baseline = Column(JSONB, nullable=False)
    created_at = Column(UTCDateTime(), nullable=False, server_default=db_now())


class ResearchBudgetAttempt(Base):
    __tablename__ = "research_budget_attempts"
    attempt_id = Column(String(36), primary_key=True)
    task_id = Column(UUID(as_uuid=True), ForeignKey("research_budgets.task_id", ondelete="CASCADE"), nullable=False)
    owner_id = Column(String(64), nullable=False)
    fencing_token = Column(Integer, nullable=False)
    node = Column(String(32), nullable=False)
    phase = Column(String(32), nullable=False)
    agent = Column(String(64), nullable=False)
    started_at = Column(UTCDateTime(), nullable=False)
    lease_until = Column(UTCDateTime(), nullable=False)
    elapsed_seconds = Column(Float, nullable=False, server_default="0")
    status = Column(String(16), nullable=False)
    fallback_tokens = Column(Integer, nullable=False, server_default="0")
    fallback_calls = Column(Integer, nullable=False, server_default="0")
    __table_args__ = (Index("ix_research_budget_attempts_task", "task_id"),
        CheckConstraint("status IN ('active', 'completed', 'failed', 'cancelled', 'abandoned')", name="ck_research_budget_attempts_status"),)


class ResearchBudgetCall(Base):
    __tablename__ = "research_budget_calls"
    call_id = Column(String(36), primary_key=True)
    attempt_id = Column(String(36), ForeignKey("research_budget_attempts.attempt_id", ondelete="CASCADE"), nullable=False)
    model = Column(String(128), nullable=False)
    reserved_tokens = Column(Integer, nullable=False)
    actual_tokens = Column(Integer, nullable=True)
    status = Column(String(16), nullable=False)
    __table_args__ = (Index("ix_research_budget_calls_attempt", "attempt_id"),
        CheckConstraint("status IN ('pending', 'completed', 'unknown')", name="ck_research_budget_calls_status"),)
