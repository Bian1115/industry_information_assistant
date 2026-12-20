"""提交者保存校验后的输入；执行器单独领取。这里没有 HTTP 或 SSE 生命周期。"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError

from core.ownership import require_owned_task
from core.time_utils import as_utc, db_now, utc_now
from models import Task, TaskEvent, ChatMessage
from service.context_policy import AGENTS, AgentCompressionSettings
from service.deep_research_v2.citation_verification import CitationVerificationOptions
from service.conversation_service import get_conversation_service
from service.任务执行上下文 import database_work

class ResearchRequest(BaseModel):
    """深度研究请求。默认全网；后端配置限定范围时请求只能在范围内收窄。"""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {
            "query": "整理阿尔茨海默病近期治疗研究进展，比较主要研究结果与局限。",
            "session_id": "0f1291cf-0f57-42c1-bff0-8d90a909488b",
            "turn_id": "8b2dd7e7-89b2-4cdd-8f14-6c2480f5a6c7",
        }
    })

    query: str = Field(min_length=1, max_length=4000)
    session_id: UUID
    turn_id: UUID
    allowed_domains: Optional[List[str]] = Field(default=None, max_length=50)
    citation_verification: Optional[CitationVerificationOptions] = Field(
        default=None, description="引用核验；未传默认从最终报告独立提取论断，检查遗漏引用、预测与事实混淆及来源支持性，Scout关。默认仅审计；report_failure_action可选audit/delete/rewrite_once，改写后失败仅记录，不中断交付；运行期间固定"
    )

    critic_enabled: Optional[bool] = None

    agent_compression: Optional[Dict[str, AgentCompressionSettings]] = Field(
        default=None, description="按 Agent 独立设置历史引用化、外置与摘要；只覆盖显式传入字段，运行期间固定"
    )

    @field_validator("agent_compression")
    @classmethod
    def validate_agents(cls, value):
        if value is not None and set(value) - set(AGENTS):
            raise ValueError("逐 Agent 压缩配置包含未知 Agent")
        return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    turn_id: UUID
    question: str = Field(min_length=1, max_length=4000)
    search_knowledge: bool = True
    search_web: bool = True
    kb_ids: Optional[List[UUID]] = None


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    search_knowledge: bool = True
    search_web: bool = True
    kb_ids: Optional[List[UUID]] = None
    history: List[Dict[str, str]]


class ResearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4000)
    allowed_domains: Optional[List[str]] = None
    citation_verification: Optional[CitationVerificationOptions] = None
    critic_enabled: Optional[bool] = None
    agent_compression: Optional[Dict[str, AgentCompressionSettings]] = None
    research_context: Dict[str, Any]


def validated_input(task_type, payload):
    if task_type not in {'chat', 'research'}:
        raise ValueError('未知任务类型')
    return (ChatInput if task_type == 'chat' else ResearchInput).model_validate(payload).model_dump(mode='json', exclude_unset=True)


def _factory():
    from core.database import SessionLocal
    return SessionLocal


def _owned(db, user_id, session_id, task_id):
    task = db.get(Task, UUID(str(task_id)))
    return require_owned_task(db, session_id=session_id, user_id=user_id, task=task)


def _task_row(user_id, session_id, task_id):
    """内部字段（租约、交付标识等）只供服务层使用，不对外返回。"""
    with _factory()() as db:
        task = _owned(db, user_id, session_id, task_id)
        return {'task_id': str(task.id), 'status': task.status, 'task_type': task.task_type,
                'error_message': task.error_message, 'graph_version': task.graph_version,
                'lease_until': task.lease_until,
                'delivered_event_id': str(task.delivered_event_id) if task.delivered_event_id else None}


def task_view(db, task):
    answer = db.scalar(select(ChatMessage.id).where(ChatMessage.task_id == task.id,
        ChatMessage.role == 'assistant').limit(1)) if task.status == 'completed' else None
    return {'task_id': str(task.id), 'task_type': task.task_type, 'status': task.status,
            'attempt': task.attempt, 'last_seq': task.next_event_seq,
            'error_code': task.error_code, 'error_message': task.error_message,
            'cancel_requested': task.cancel_requested_at is not None,
            'answer_message_id': str(answer) if answer else None}


def read_task(user_id, session_id, task_id):
    with _factory()() as db:
        return task_view(db, _owned(db, user_id, session_id, task_id))


def read_events(user_id, session_id, task_id, after_seq=0, limit=500):
    from service.research_events import replay_events
    if after_seq < 0 or not 1 <= limit <= 2000:
        raise ValueError('事件游标或条数不合法')
    with _factory()() as db:
        task = _owned(db, user_id, session_id, task_id)
        rows = db.scalars(select(TaskEvent).where(TaskEvent.task_id == task.id,
            TaskEvent.seq > after_seq).order_by(TaskEvent.seq).limit(limit + 1)).all()
        return {'task_id': str(task.id), 'events': list(replay_events(rows[:limit])),
                'last_seq': rows[min(len(rows), limit)-1].seq if rows else after_seq,
                'has_more': len(rows) > limit}


def request_task_cancel(user_id, session_id, task_id):
    from service.research_events import lock_task
    with _factory()() as db:
        task = lock_task(db, task_id)
        require_owned_task(db, session_id=session_id, user_id=user_id, task=task)
        if task.status in {'queued', 'running'} and task.cancel_requested_at is None:
            task.cancel_requested_at = db.scalar(select(db_now()))
            db.commit()
        return {'task_id': str(task.id), 'status': task.status}


def _existing(user_id, session_id, turn_id):
    with _factory()() as db:
        get_conversation_service().require_session(db, str(session_id), str(user_id))
        task = db.scalar(select(Task).where(Task.session_id == UUID(str(session_id)),
                                           Task.turn_id == UUID(str(turn_id))))
        if task is not None:
            return {'kind': 'task', 'task_id': str(task.id), 'status': task.status, 'created': False}


def _prepare(user_id, request, task_type):
    conversations = get_conversation_service()
    with _factory()() as db:
        session = conversations.require_session(db, str(request.session_id), str(user_id))
        if task_type == 'research':
            message = conversations.save_user_message(db, session, str(request.turn_id), request.query)
            if message.content != request.query:
                raise ValueError('turn_id 已用于另一条用户消息')
            completed = conversations.get_turn_message(db, str(session.id), str(request.turn_id), 'assistant')
            if completed and ((completed.references_data or {}).get('session_task') or {}).get('status') == 'clarify':
                return {'kind': 'clarification', 'message_id': str(completed.id)}
        else:
            return conversations.get_prompt_history(db, str(session.id), user_id=str(user_id),
                exclude_turn_id=str(request.turn_id), current_query=request.question)


def _save_submission(user_id, request, task_type, payload):
    conversations = get_conversation_service()
    sid, uid, turn = request.session_id, UUID(str(user_id)), request.turn_id
    # 先插入/锁定任务，再锁会话。冲突时撤销事务后回读，绝不持会话锁等待 Task。
    for retry in range(3):
        try:
            with _factory()() as db:
                conversations.require_session(db, str(sid), str(uid))
                ident = db.scalar(insert(Task).values(id=uuid4(), session_id=sid, user_id=uid,
                    turn_id=turn, task_type=task_type, status='queued', input_payload=payload)
                    .on_conflict_do_nothing(index_elements=['session_id', 'turn_id']).returning(Task.id))
                if ident is None:
                    db.rollback()
                    return _existing(uid, sid, turn)
                session = conversations.require_session(db, str(sid), str(uid))
                content = request.question if task_type == 'chat' else request.query
                message = conversations.stage_user_message(db, session, str(turn), content, task_id=str(ident))
                if message.content != content:
                    raise ValueError('turn_id 已用于另一条用户消息')
                message.task_id = ident
                db.commit()
                return {'kind': 'task', 'task_id': str(ident), 'status': 'queued', 'created': True}
        except OperationalError as exc:
            if getattr(exc.orig, 'pgcode', None) not in {'40001', '40P01'} or retry == 2:
                raise


async def submit_task(user_id, session_id, turn_id, task_type, input):
    existing = await database_work(_existing, user_id, session_id, turn_id)
    if existing:
        return existing
    if task_type not in {'chat', 'research'}:
        raise ValueError('未知任务类型')
    model = ChatRequest if task_type == 'chat' else ResearchRequest
    request = model.model_validate({**input, 'session_id': session_id, 'turn_id': turn_id})
    payload = request.model_dump(mode='json', exclude={'session_id', 'turn_id'}, exclude_unset=True)
    if task_type == 'research':
        from service.deep_research_v2.service import DeepResearchV2Service
        DeepResearchV2Service().resolve_allowed_domains(request.allowed_domains)
    prepared = await database_work(_prepare, user_id, request, task_type)
    if task_type == 'chat':
        payload['history'] = prepared
    else:
        if prepared:
            return prepared
        from service.research_context_service import get_research_context_service
        from service.session_task_service import fallback_task, SessionTaskBudgetExceeded
        try:
            context = await database_work(get_research_context_service().build,
                user_id=str(user_id), session_id=str(session_id), current_turn_id=str(turn_id),
                current_query=request.query, resolve_query=True)
        except SessionTaskBudgetExceeded:
            raise
        except Exception as exc:
            from service.semantic_context_service import SemanticContextError, semantic_context_enabled
            if isinstance(exc, SemanticContextError) or semantic_context_enabled():
                raise
            context = {'original_query': request.query, 'resolved_query': request.query,
                'conversation_context': [], 'session_task': fallback_task(request.query, '会话上下文构建失败')}
        decision = context.get('session_task') or {}
        if decision.get('status') == 'clarify':
            def save_clarification():
                with _factory()() as db:
                    message = get_conversation_service().save_assistant_message(db, str(session_id), str(user_id),
                        str(turn_id), decision['clarification_question'], references_data={
                            'session_task': decision, 'session_task_metrics': context.get('task_metrics', {})})
                    return {'kind': 'clarification', 'message_id': str(message.id)}
            return await database_work(save_clarification)
        payload['research_context'] = context
    return await database_work(_save_submission, user_id, request, task_type, validated_input(task_type, payload))


async def read_state(user_id, session_id, task_id, checkpointer):
    from service.deep_research_v2.service import DeepResearchV2Service
    from service.deep_research_v2.progress import pending_progress
    task = await database_work(_task_row, user_id, session_id, task_id)
    if task['task_type'] != 'research':
        raise ValueError('只有研究任务有图状态')
    state = await DeepResearchV2Service(checkpointer).read_state(str(task_id))
    research = state.pop('research')
    state.update(pipeline='graph', task_status=task['status'],
        error=task['error_message'] or '',
        graph_version=state.get('graph_version') or task['graph_version'] or '')
    state['query'] = state['original_query'] = research.get('original_query') or research.get('query','')
    state['resolved_query'] = research.get('resolved_query') or research.get('query','')
    state['delivery_pending'] = bool(state.get('delivery_ready') and not task['delivered_event_id'])
    expired = task['status'] == 'running' and (task['lease_until'] is None or as_utc(task['lease_until']) <= utc_now())
    state['resumable'] = bool(state.get('exists') and expired and (state.get('resumable') or state['delivery_pending']))
    state['draft'] = research
    state['progress'] = None
    if state.get('pending_nodes') and task['status'] != 'completed':
        def latest():
            with _factory()() as db:
                _owned(db, user_id, session_id, task_id)
                row = db.query(TaskEvent).filter(TaskEvent.task_id == UUID(str(task_id)),
                    TaskEvent.item_type == 'stage',
                    TaskEvent.event_type.in_(('item_started', 'item_completed')),
                    TaskEvent.payload.has_key('progress')).order_by(TaskEvent.seq.desc()).first()
                return row.payload if row else None
        payload = await database_work(latest)
        if payload:
            state['progress'] = pending_progress(state, payload)
    return state
