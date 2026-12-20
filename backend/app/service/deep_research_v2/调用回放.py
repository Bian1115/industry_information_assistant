"""为同一 LangGraph 阶段重跑分配相同的调用编号。"""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from json import dumps
from urllib.parse import quote
from uuid import UUID, uuid4, uuid5

from langgraph.config import get_config

from service.agent_history import content_hash
from service.任务执行上下文 import current_task_attempt


CALL_NAMESPACE = UUID("61950c41-60d0-46fa-b57d-cb7011039da5")
PROGRESS_NAMESPACE = UUID("d5c32513-7c91-4302-b327-396c06f68b21")


@dataclass
class ReplayProgress:
    hit_counts: dict[str, int] = field(default_factory=lambda: {"llm": 0, "tool": 0})
    finished: bool = False


@dataclass(frozen=True)
class ReplayContext:
    task_id: str
    stage_key: str
    on_resume_live: Callable[[int, int], None] | None = None
    scope_path: tuple[str, ...] = ()
    counters: dict[tuple[str, ...], int] = field(default_factory=dict)
    progress: ReplayProgress = field(default_factory=ReplayProgress)
    event_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    streamed_items: set[str] = field(default_factory=set)


_replay: ContextVar[ReplayContext | None] = ContextVar("call_replay", default=None)


@contextmanager
def bind_replay(task_id: str, node: str, *, on_resume_live: Callable[[int, int], None] | None = None):
    """由节点从 LangGraph 获取步号，并为本次执行重新开始计数。"""
    step = get_config()["metadata"]["langgraph_step"]
    context = ReplayContext(task_id, f"{node}:{step}", on_resume_live=on_resume_live)
    token = _replay.set(context)
    try:
        yield context
    finally:
        _replay.reset(token)


@contextmanager
def call_scope(name: str):
    context = _replay.get()
    if context is None:
        yield
        return
    # 每个并发分支有自己的路径，阶段内的计数和命中统计由所有分支共享。
    token = _replay.set(replace(context, scope_path=(*context.scope_path, name)))
    try:
        yield
    finally:
        _replay.reset(token)


def next_call_id(kind: str, name: str) -> str:
    context = _replay.get()
    if context is None:
        return str(uuid4())
    path = context.scope_path
    sequence = context.counters.get(path, 0) + 1
    context.counters[path] = sequence
    scope_parts = [quote(part, safe=":") for part in path]
    call_key = "/".join([*scope_parts, f"{quote(kind, safe='')}:{quote(name, safe=':')}#{sequence}"])
    return str(uuid5(CALL_NAMESPACE, f"{context.task_id}|{context.stage_key}|{call_key}"))


def input_digest(payload) -> str:
    return content_hash(payload)


def replay_is_bound() -> bool:
    return _replay.get() is not None


def current_stage_key() -> str | None:
    context = _replay.get()
    return context.stage_key if context else None


def identify_progress_event(event: dict) -> dict:
    context = _replay.get()
    if context is None or not event.get("type") or not event.get("item_id"):
        return event
    item_id, event_type = event["item_id"], event["type"]
    if event_type == "content_delta":
        context.streamed_items.add(item_id)
        return event
    key = item_id, event_type
    counts = context.event_counts
    sequence = counts.get(key, 0) + 1
    counts[key] = sequence
    identity = str(context.task_id), *key, sequence
    replay_intent = uuid5(PROGRESS_NAMESPACE, dumps(identity, separators=(",", ":")))
    if item_id in context.streamed_items:
        live_intent = uuid5(replay_intent, f"task_attempt:{current_task_attempt()}")
        return {**event, "_progress_intent": str(live_intent), "_replay_progress_intent": str(replay_intent)}
    return {**event, "_progress_intent": str(replay_intent)}


def record_hit(kind: str) -> None:
    if context := _replay.get():
        context.progress.hit_counts[kind] += 1


def hits() -> dict[str, int]:
    context = _replay.get()
    return context.progress.hit_counts.copy() if context else {"llm": 0, "tool": 0}


def finish_replay() -> None:
    """首次转入实时调用或阶段结束时，通知节点显示此前的命中次数。"""
    context = _replay.get()
    if context is None or context.progress.finished:
        return
    context.progress.finished = True
    counts = context.progress.hit_counts
    if context.on_resume_live is not None and (counts["llm"] or counts["tool"]):
        context.on_resume_live(counts["llm"], counts["tool"])
