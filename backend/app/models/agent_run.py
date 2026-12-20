"""模型调用记录；数据库在删除所属任务时级联删除记录。"""
import uuid
from sqlalchemy import (
    true,
    Column, String, Text, Float, Integer, Boolean, Index, ForeignKey
)
from sqlalchemy.dialects.postgresql import UUID

from core.database import Base
from core.time_utils import UTCDateTime, utc_now, db_now


class AgentRun(Base):
    """一次模型调用的输入输出、消耗、耗时和结果。"""
    __tablename__ = "agent_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)

    # ---- 关联信息 ----
    task_id = Column(UUID(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True)

    # ---- 调用主体 ----
    agent_name = Column(String(64), index=True, nullable=False, comment="Agent 名称")
    model = Column(String(64), comment="使用的模型")
    phase = Column(String(32), comment="所处阶段 planning/researching/...")
    iteration = Column(Integer, server_default="0", comment="第几轮迭代")

    # ---- 调用参数 ----
    temperature = Column(Float, comment="温度参数")
    json_mode = Column(Boolean, comment="是否强制 JSON 输出")

    # ---- 消耗与耗时 ----
    prompt_tokens = Column(Integer, comment="输入 token")
    completion_tokens = Column(Integer, comment="输出 token")
    total_tokens = Column(Integer, comment="总 token")
    duration_ms = Column(Integer, comment="耗时（毫秒）")

    # ---- 结果 ----
    success = Column(Boolean, server_default=true(), index=True, comment="调用是否成功")
    error_type = Column(String(128), comment="异常类名")
    error_message = Column(Text, comment="异常信息")

    # ---- JSON 解析质量（本项目最脆弱的一环）----
    # parse_ok=None 表示这次调用不需要解析 JSON
    parse_ok = Column(Boolean, comment="JSON 是否解析成功")
    parse_strategy = Column(
        String(32),
        comment="命中哪层兜底: direct/code_block/braces/literal_eval/failed"
    )

    # ---- 载荷快照（默认截断，避免表膨胀）----
    input_preview = Column(Text, comment="输入截断快照")
    output_preview = Column(Text, comment="输出截断快照")

    created_at = Column(UTCDateTime(), server_default=db_now(), index=True)

    __table_args__ = (
        # 翻某次研究的完整调用链：按 task 查 + 按时间排
        Index("ix_agent_runs_task_created", "task_id", "created_at"),
        # 按 Agent 统计失败率
        Index("ix_agent_runs_agent_success", "agent_name", "success"),
    )

    def to_dict(self, include_payload: bool = False):
        result = {
            "id": str(self.id),
            "task_id": str(self.task_id),
            "agent_name": self.agent_name,
            "model": self.model,
            "phase": self.phase,
            "iteration": self.iteration,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error_type": self.error_type,
            "parse_ok": self.parse_ok,
            "parse_strategy": self.parse_strategy,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if include_payload:
            result["input_preview"] = self.input_preview
            result["output_preview"] = self.output_preview
            result["error_message"] = self.error_message
        return result
