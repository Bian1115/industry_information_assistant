# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""研究终态的幂等业务交付。

图检查点是执行位置与业务状态的权威来源；本模块负责把"图已经跑完"翻译成
"用户可见的交付"：最终报告、参考文献、运行终态和一条完成事件。

三件事的一致性不是靠跨组件原子提交实现的（图检查点由 LangGraph 自己提交，
不在下面这个事务里），而是靠：
  1. 交付本身在**一个** SQLAlchemy 事务内完成；
  2. 以 (task_id, checkpoint_id, task_completed) 作为幂等标识，重复交付
     直接返回已有完成事件，不产生第二份报告或第二个完成序号；
  3. 图已完成但交付未提交时，可在下次打开报告或后台对账时从终态检查点补齐。
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.exc import IntegrityError

from service.research_events import (
    ResearchEventEnvelope,
    ResearchEventRecorder,
    TaskLease,
    TaskLeaseLost,
)

from .state import GRAPH_VERSION, citation_verification_status

logger = logging.getLogger("DeepResearchDelivery")


class ResearchDeliveryError(RuntimeError):
    """终态交付失败；调用方不得据此对外宣布完成。"""


def checkpoint_id_of(snapshot: Any) -> str:
    """从快照配置中取稳定的 checkpoint 标识。"""
    config = getattr(snapshot, "config", None) or {}
    checkpoint_id = str(
        (config.get("configurable") or {}).get("checkpoint_id") or ""
    ).strip()
    if not checkpoint_id:
        raise ResearchDeliveryError("图快照缺少 checkpoint_id，拒绝交付")
    return checkpoint_id


def build_ui_references(research: Dict[str, Any]) -> List[Dict[str, Any]]:
    """构建前端友好的参考文献列表；只做字段整理，不新增来源。"""
    facts = [f for f in (research.get("facts") or []) if isinstance(f, dict)]
    result: List[Dict[str, Any]] = []
    for index, ref in enumerate(research.get("references") or []):
        if not isinstance(ref, dict):
            continue
        url = str(ref.get("url") or ref.get("link") or "")
        fact = next(
            (f for f in facts if str(f.get("source_url") or "") == url), None
        )
        title = str(ref.get("source") or ref.get("marker") or "")
        if not title and fact:
            content = str(fact.get("content") or "")
            title = content[:50] + "..." if len(content) > 50 else content
        result.append({
            "id": ref.get("id", index + 1),
            "title": title or f"来源 {index + 1}",
            "link": url,
            "content": str((fact or {}).get("content") or "")[:200],
            "source": "web",
        })
    return result


def build_complete_event(
    research: Dict[str, Any],
    *,
    task_id: str,
    checkpoint_id: str,
    attempt: int,
) -> Dict[str, Any]:
    """组装完成事件载荷。

    这里刻意区分三件不同的事：执行已结束（status/completion_reason）、
    报告审核结论（quality_verdict）、以及引用核验是否执行过
    （citation_verification 默认 not_executed，开启后返回真实审计）。任何一项都不能替代另一项。
    """
    from service.research_events import task_event
    return task_event(task_id, attempt, "task_completed", **{
        "checkpoint_id": checkpoint_id,
        "graph_version": research.get("graph_version") or GRAPH_VERSION,
        "final_report": str(research.get("final_report") or ""),
        "references": build_ui_references(research),
        "completion_reason": str(research.get("completion_reason") or ""),
        "quality_score": research.get("quality_score", 0.0),
        "quality_score_status": research.get("quality_score_status", "not_reviewed"),
        "quality_score_basis": research.get("quality_score_basis", "not_reviewed"),
        "quality_dimension_scores": research.get("quality_dimension_scores", {}),
        "quality_verdict": research.get("quality_verdict", "not_reviewed"),
        "citation_verification": research.get(
            "citation_verification"
        ) or citation_verification_status(),
        "unresolved_issues": research.get("unresolved_issues", 0),
        "critic_feedback": research.get("critic_feedback", []),
        "writer_revision_records": research.get("writer_revision_records", []),
        "writer_feedback_responses": research.get("writer_feedback_responses", []),
        "citation_verification_config": research.get("citation_verification_config", {"scout_facts": False, "report_claims": False}),
        "scout_citation_verification": research.get("scout_citation_verification") or citation_verification_status(),
        "citation_repair": research.get("citation_repair", {}),
        "iterations": research.get("iteration", 0),
        "facts_count": len(research.get("facts") or []),
        "allowed_domains": list(research.get("allowed_domains") or []),
        "claims": research.get("claims", []),
        "verified_citation_bindings": research.get("verified_citation_bindings", []),
        "retrieved_citation_bindings": research.get("retrieved_citation_bindings", []),
        "citation_retrieval_status": research.get("citation_retrieval_status", {}),
        "evidence_extraction_metrics": research.get("evidence_extraction_metrics", []),
        "research_contract": research.get("research_contract", {}),
        "execution_plan": research.get("execution_plan", "replan"),
        "session_task": research.get("session_task", {}),
        "session_task_metrics": research.get("session_task_metrics", {}),
    })


def make_commit_result(
    *,
    recorder: ResearchEventRecorder,
    lease: Optional[TaskLease],
    task_id: str,
    session_id: str,
    user_id: str,
    turn_id: Optional[str],
    session_factory: Optional[Callable[[], Any]] = None,
) -> Callable[[Any], "ResearchEventEnvelope"]:
    """构造闭包形式的 ``commit_result``。

    权限信息（run / session / user / 租约）来自这里的闭包，不从模型输出读取：
    图状态里任何自称的用户或会话都不得影响写入目标。
    """

    def commit_result(snapshot: Any) -> ResearchEventEnvelope:
        from core.database import SessionLocal
        from models.chat import ChatMessage
        from models.task import TaskEvent, Task
        from service.conversation_service import get_conversation_service

        factory = session_factory or SessionLocal
        checkpoint_id = checkpoint_id_of(snapshot)
        research = dict((getattr(snapshot, "values", None) or {}).get("research") or {})
        report = str(research.get("final_report") or "").strip()
        if research.get("status") != "completed" or not report:
            raise ResearchDeliveryError("图未产生完整交付结果，拒绝交付")

        from service.research_events import lock_task, validate_task_lease
        from core.ownership import require_owned_task
        from core.time_utils import utc_now
        if lease is None:
            raise ResearchDeliveryError("交付必须持有任务租约")
        # 终态意图由 task/checkpoint 决定；提交响应丢失后仍能定位同一交付。
        intent_id = str(uuid.uuid5(uuid.UUID(str(task_id)), "task_completed:" + checkpoint_id))
        with factory() as db:
            task = lock_task(db, task_id)
            require_owned_task(db, session_id=session_id, user_id=user_id, task=task)
            delivered = db.query(TaskEvent).filter(TaskEvent.task_id == task.id,
                                                   TaskEvent.event_type == "task_completed").one_or_none()
            if delivered is not None:
                if (str(task.delivered_event_id) != str(delivered.intent_id)
                        or delivered.payload.get("checkpoint_id") != checkpoint_id
                        or delivered.payload.get("final_report", "").strip() != report):
                    raise ResearchDeliveryError("重复交付与已保存终态不一致")
                return recorder._from_row(delivered)
            validate_task_lease(db, task, lease)
            if turn_id is None or str(task.turn_id) != str(turn_id):
                raise ResearchDeliveryError("交付轮次与任务不一致")
            from service.research_control import ResearchCancelledError
            from service.任务执行上下文 import check_execution
            check_execution(task_id, lease.fencing_token, terminal=False)
            if task.cancel_requested_at is not None:
                raise ResearchCancelledError('已取消')
            event = build_complete_event(research, task_id=task_id, checkpoint_id=checkpoint_id, attempt=task.attempt)
            payload = event["payload"]
            from service.session_task_service import outline_sections
            message = get_conversation_service().stage_assistant_message(
                db, session_id=str(task.session_id), user_id=str(task.user_id), turn_id=str(task.turn_id),
                content=report, task_id=str(task.id), replace_clarification=True,
                references_data={"references": payload["references"], "research_contract": payload["research_contract"],
                    "execution_plan": payload["execution_plan"], "session_task_metrics": payload["session_task_metrics"],
                    "outline_sections": outline_sections(research.get("outline") or []),
                    "outline_checkpoint_id": checkpoint_id},
            )
            if str(message.task_id) != str(task.id) or message.content.strip() != report:
                raise ResearchDeliveryError("同轮回答已存在且与任务报告不同")
            envelope = recorder.record_in_session(db, event, intent_id=intent_id)
            validate_task_lease(db, task, lease)
            task.status = "completed"
            task.owner_id = task.lease_until = None
            task.graph_version = payload["graph_version"]
            task.final_checkpoint_id = checkpoint_id
            task.delivered_event_id = uuid.UUID(envelope.intent_id)
            task.finished_at = task.updated_at = utc_now()
            db.commit()
            return envelope

    return commit_result
