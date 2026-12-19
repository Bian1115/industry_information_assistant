"""按研究 run、智能体、子任务保存的 PostgreSQL 工作历史。

ContextVar 只传递本次执行身份，不把数据库连接放进 LangGraph 状态。
一次工具调用由 call_id 关联输入/输出；并行返回顺序与发起顺序分别保留。
历史服务仅清洗 PostgreSQL 不接受的空字符并记录审计，摘要覆盖游标只影响后续输入的组装。
"""

from __future__ import annotations

import asyncio
from service.任务执行上下文 import database_work
import hashlib
import json
import logging
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from sqlalchemy import select, update, func, text
from sqlalchemy.dialects.postgresql import insert

from core.time_utils import db_now, utc_now, as_utc
from core.database import SessionLocal
from models.agent_history import AgentContext, AgentMessage
from models.task import Task
from service.context_policy import storage_context_key

logger = logging.getLogger(__name__)
CALL_RECORD_GROUPS = {
    "llm_input": "inputs", "tool_input": "inputs",
    "llm_output": "outputs", "llm_response": "outputs", "tool_output": "outputs",
    "llm_error": "errors", "tool_error": "errors",
}


def sanitize_history_payload(value: Any) -> tuple[Any, int]:
    """复制 JSON 值并仅移除实际 NUL；键不改名，避免静默合并不同字段。"""
    if isinstance(value, str):
        return value.replace("\x00", ""), value.count("\x00")
    if isinstance(value, (list, tuple)):
        items = [sanitize_history_payload(item) for item in value]
        return [item for item, _ in items], sum(count for _, count in items)
    if isinstance(value, dict):
        result, removed = {}, 0
        for key, item in value.items():
            if isinstance(key, str) and "\x00" in key:
                raise ValueError("工作历史 JSON 字段名含空字符，不能安全改名")
            result[key], count = sanitize_history_payload(item)
            removed += count
        return result, removed
    return value, 0


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def exception_details(exc: BaseException) -> dict:
    details = {"error_type": type(exc).__name__, "error_module": type(exc).__module__, "message": str(exc)}
    if exc.__cause__ is not None:
        details.update(cause_type=type(exc.__cause__).__name__, cause_message=str(exc.__cause__))
    if getattr(exc, "summary_phase", None):
        details["phase"] = exc.summary_phase
    return details


class AgentHistoryError(RuntimeError):
    """持久化失败必须中止本节点，不能伪装成已记录。"""
    code = "agent_history_persistence_failed"


@dataclass(frozen=True)
class HistoryScope:
    store: Any
    task_id: str
    session_id: str
    user_id: str | None
    node: str = ""
    context_key: str = "main"
    invocation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    contract: dict = field(default_factory=dict)
    fencing_token: int | None = None
    context_policy: dict | None = None


_scope: ContextVar[HistoryScope | None] = ContextVar("agent_history_scope", default=None)


def current_history_scope() -> HistoryScope | None:
    return _scope.get()


@contextmanager
def bind_agent_history(scope: HistoryScope | None):
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def agent_subtask(context_key: str):
    """并行子任务必须给出稳定业务 key；恢复时复用，不按请求序号猜测。"""
    scope = _scope.get()
    with bind_agent_history(replace(scope, context_key=context_key) if scope else None):
        yield


class PostgresAgentHistory:
    def __init__(self, session_factory=None):
        from core.database import SessionLocal as current_factory
        self.session_factory = session_factory or current_factory

    @contextmanager
    def _transaction(self, scope):
        with self.session_factory.begin() as db:
            yield db
            self._authorize(db, scope)  # 提交前复检当前令牌及本地停止标记，失权则回滚历史/摘要。

    @staticmethod
    def _authorize(db, scope):
        from service.任务执行上下文 import check_execution, register_transaction
        execution = check_execution(scope.task_id, scope.fencing_token)
        if execution is not None:
            register_transaction(db, execution)
        # 与租约接管共用 run 行锁，防止验证后旧执行器仍然提交摘要。
        from service.research_events import lock_task
        run = lock_task(db, scope.task_id)
        owner = str(run.user_id) if run and run.user_id else None
        if not run or str(run.session_id) != str(scope.session_id) or owner != (str(scope.user_id) if scope.user_id else None):
            raise PermissionError("智能体历史不属于当前研究运行/用户")
        if scope.fencing_token is None or run.fencing_token != scope.fencing_token or run.status != "running":
            raise AgentHistoryError("智能体执行租约已被新执行器接管")

    def _context(self, db, scope, agent, *, create=True):
        self._authorize(db, scope)
        if not agent or len(agent) > 64 or not scope.context_key or len(scope.context_key) > 128:
            raise ValueError("智能体或子任务标识不合法")
        context_key = storage_context_key(scope)
        task_uuid = uuid.UUID(str(scope.task_id))
        if create:
            context_id = uuid.uuid5(task_uuid, canonical_json([agent, context_key]))
            db.execute(insert(AgentContext).values(id=context_id, task_id=task_uuid,
                agent_name=agent, context_key=context_key).on_conflict_do_nothing(
                    index_elements=["task_id", "agent_name", "context_key"]))
        result = db.execute(select(AgentContext).where(AgentContext.task_id == task_uuid,
            AgentContext.agent_name == agent, AgentContext.context_key == context_key).with_for_update())
        return result.scalar_one() if create else result.scalar_one_or_none()

    @staticmethod
    def _message(row):
        return {
            "source_id": str(row.id), "seq": row.seq, "kind": row.kind,
            "call_id": str(row.call_id), "invocation_id": str(row.invocation_id),
            "node": row.node, "payload": row.payload, "content_hash": row.content_hash,
            "task_id": str(row.task_id),
        }

    def _append(self, scope, agent, kind, payload, call_id, event_id):
        # 复制且校验 JSON，调用者后续修改对象不会改变快照。
        payload = json.loads(canonical_json(payload))
        cleaned, removed = sanitize_history_payload(payload)
        if removed:
            logger.warning(
                "工作历史空字符清洗 run=%s agent=%s kind=%s call_id=%s removed=%d raw_sha256=%s",
                scope.task_id, agent, kind, call_id, removed, content_hash(payload),
            )
        payload = cleaned
        digest = content_hash(payload)
        with self._transaction(scope) as db:
            ctx = self._context(db, scope, agent)
            # 原子分配序号；同一上下文的并发写在此行锁上串行化。
            seq = db.execute(update(AgentContext).where(AgentContext.id == ctx.id).values(
                next_seq=AgentContext.next_seq + 1, updated_at=db_now(),
            ).returning(AgentContext.next_seq)).scalar_one()
            existing = db.get(AgentMessage, uuid.UUID(event_id))
            if existing:
                if existing.context_id != ctx.id or str(existing.task_id) != str(scope.task_id) or existing.content_hash != digest or existing.kind != kind or str(existing.call_id) != call_id:
                    raise ValueError("历史幂等键对应的原文发生变化")
                # 重复提交不消耗一个新序号。
                db.execute(update(AgentContext).where(AgentContext.id == ctx.id).values(next_seq=seq - 1, updated_at=db_now()))
                return self._message(existing)
            row = AgentMessage(
                id=uuid.UUID(event_id), context_id=ctx.id, task_id=uuid.UUID(str(scope.task_id)), seq=seq, kind=kind,
                call_id=uuid.UUID(call_id), invocation_id=uuid.UUID(scope.invocation_id),
                node=scope.node, payload=payload, content_hash=digest,
            )
            db.add(row)
            db.flush()
            return self._message(row)

    async def append(self, scope, agent, kind, payload, call_id, *, event_id=None):
        try:
            return await database_work(self._append, scope, agent, kind, payload, str(call_id), event_id or str(uuid.uuid4()))
        except (PermissionError, ValueError):
            raise
        except Exception as exc:
            raise AgentHistoryError("智能体工作历史保存失败") from exc

    def _load(self, scope, agent, replay_only=False):
        with self._transaction(scope) as db:
            ctx = self._context(db, scope, agent)
            # 一致视图：短暂锁定 context，与 append/save_summary 共用同一锁。
            db.refresh(ctx, with_for_update=True)
            query = select(AgentMessage).where(
                AgentMessage.context_id == ctx.id,
                AgentMessage.task_id == uuid.UUID(str(scope.task_id)),
            )
            if replay_only:
                query = query.where(AgentMessage.kind.in_([
                    "llm_input", "llm_output", "llm_intermediate", "history_read", "llm_error",
                    "tool_input", "tool_output", "tool_error",
                    "input_history_view",  # 旧版缓存保留审计，不直接作为对话回放。
                ]), AgentMessage.seq > ctx.covered_seq)
            rows = db.execute(query.order_by(AgentMessage.seq)).scalars().all()
            task_ids = {row.task_id for row in rows}
            statuses = dict(db.execute(select(Task.id, Task.status).where(
                Task.id.in_(task_ids))).all()) if task_ids else {}
            return {
                "context_id": str(ctx.id), "summary": ctx.summary,
                "summary_version": ctx.summary_version, "covered_seq": ctx.covered_seq,
                "summary_metadata": ctx.summary_metadata,
                "offloaded_source_ids": ctx.offloaded_source_ids,
                "task_statuses": {str(k): v for k, v in statuses.items()},
                "messages": [self._message(row) for row in rows],
            }

    async def load(self, scope, agent, *, replay_only=False):
        return await database_work(self._load, scope, agent, replay_only)

    def _find_call(self, scope, agent, call_id):
        records = {"inputs": [], "outputs": [], "errors": []}
        with self._transaction(scope) as db:
            ctx = self._context(db, scope, agent, create=False)
            if ctx is None:
                return records
            query = select(AgentMessage.kind, AgentMessage.invocation_id, AgentMessage.payload,
                           AgentMessage.content_hash).where(
                AgentMessage.task_id == uuid.UUID(str(scope.task_id)),
                AgentMessage.call_id == uuid.UUID(str(call_id)),
                AgentMessage.kind.in_(CALL_RECORD_GROUPS),
                AgentMessage.context_id == ctx.id,
            ).order_by(AgentMessage.seq)
            for kind, invocation_id, payload, digest in db.execute(query):
                records[CALL_RECORD_GROUPS[kind]].append({
                    "invocation_id": str(invocation_id), "payload": payload, "content_hash": digest,
                })
        return records

    async def find_call(self, scope, agent, call_id):
        """按调用编号读取当前任务、智能体和子任务的记录，保留每次执行的身份。"""
        return await database_work(self._find_call, scope, agent, call_id)

    async def load_tool_sources(self, scope, agent, *, through_seq):
        """仅供本地引用匹配回查已覆盖的工具结果，不把旧正文重新加入模型上下文。"""
        def read():
            with self._transaction(scope) as db:
                ctx = self._context(db, scope, agent)
                rows = db.execute(select(AgentMessage).where(
                    AgentMessage.context_id == ctx.id,
                    AgentMessage.task_id == uuid.UUID(str(scope.task_id)),
                    AgentMessage.kind == "tool_output",
                    AgentMessage.seq <= through_seq,
                ).order_by(AgentMessage.seq)).scalars().all()
                return [self._message(row) for row in rows]
        return await database_work(read)

    async def read_source(self, scope, agent, source_id):
        """内部受控回读：仅当前run、当前agent/subtask的原文。"""
        def read():
            with self._transaction(scope) as db:
                ctx = self._context(db, scope, agent)
                row = db.execute(select(AgentMessage).where(
                    AgentMessage.id == uuid.UUID(source_id),
                    AgentMessage.context_id == ctx.id,
                    AgentMessage.task_id == uuid.UUID(str(scope.task_id)),
                )).scalar_one_or_none()
                if row is None:
                    raise PermissionError("无法读取其他上下文的原文")
                return self._message(row)
        return await database_work(read)

    async def save_summary(self, scope, agent, *, expected_version, covered_seq, summary, metadata):
        def save():
            with self._transaction(scope) as db:
                ctx = self._context(db, scope, agent)
                result = db.execute(update(AgentContext).where(
                    AgentContext.id == ctx.id,
                    AgentContext.summary_version == expected_version,
                    AgentContext.covered_seq < covered_seq,
                    AgentContext.next_seq >= covered_seq,
                ).values(summary=summary, covered_seq=covered_seq,
                         summary_version=expected_version + 1,
                         summary_metadata=metadata, updated_at=db_now()))
                return result.rowcount == 1
        return await database_work(save)

    async def mark_offloaded(self, scope, agent, source_ids):
        def save():
            with self._transaction(scope) as db:
                ctx = self._context(db, scope, agent)
                db.refresh(ctx, with_for_update=True)
                ctx.updated_at = utc_now()
                ctx.offloaded_source_ids = sorted(set(ctx.offloaded_source_ids) | set(source_ids))
        await database_work(save)

    async def update_summary_metadata(self, scope, agent, *, expected_version, expected_summary_hash, metadata):
        """核验只注释已经保存的同一版本正文，不覆盖并发产生的新摘要。"""
        def save():
            with self._transaction(scope) as db:
                ctx = self._context(db, scope, agent)
                db.refresh(ctx, with_for_update=True)
                if ctx.summary_version != expected_version or content_hash(ctx.summary) != expected_summary_hash:
                    return False
                ctx.updated_at = utc_now()
                ctx.summary_metadata = json.loads(canonical_json(metadata))
                return True
        return await database_work(save)


async def record_agent_message(agent, kind, payload, call_id, *, scope=None, event_id=None):
    scope = scope or current_history_scope()
    if scope is None:
        return None  # 无研究运行身份的离线调用由调用方显式注入 scope。
    try:
        if event_id is not None:
            return await scope.store.append(scope, agent, kind, payload, call_id, event_id=event_id)
        return await scope.store.append(scope, agent, kind, payload, call_id)
    except AgentHistoryError:
        raise
    except Exception as exc:
        raise AgentHistoryError("智能体历史保存或归属校验失败") from exc


async def record_summary_source(scope, agent, kind, payload, call_id):
    """相同调用与同一份摘要材料复用原文行，模型看到的来源编号也保持相同。"""
    identity = (str(scope.task_id), agent, scope.context_key, str(call_id), kind, content_hash(payload))
    event_id = str(uuid.uuid5(uuid.NAMESPACE_URL, canonical_json(identity)))
    return await record_agent_message(agent, kind, payload, call_id, scope=scope, event_id=event_id)
