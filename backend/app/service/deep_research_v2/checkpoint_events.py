"""从已提交账本发送阶段、报告和普通进度事件。

阶段和报告的完成通知绑定完整 checkpoint，章节完成通知随进度队列提交。
事件账本同时作为事务发件箱；不新增另一份待发送状态。
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing, contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from service.research_events import (
    ResearchEventEnvelope, ResearchEventPersistenceError, make_research_event,
)

EVENTS_CHANNEL = "checkpoint_events"
_progress_sink = ContextVar("research_progress_sink", default=None)
_progress_state = ContextVar("research_progress_state", default=None)


def requires_commit(event: dict) -> bool:
    kind, event_type = event.get("item_type"), event.get("type")
    return event_type == "item_completed" and kind in {"stage", "report"}


def event_intent(event: dict) -> dict:
    # ID 随产物保存。aput 重试或后续快照再次包含此意图时沿用同一 ID。
    return {"intent_id": str(uuid4()), "event": deepcopy(event)}


def envelope_from_row(row) -> ResearchEventEnvelope:
    from core.time_utils import as_utc
    return ResearchEventEnvelope(
        task_id=str(row["task_id"]), intent_id=str(row["intent_id"]), seq=row["seq"],
        event_type=row["event_type"], item_id=row["item_id"], parent_item_id=row["parent_item_id"],
        item_type=row["item_type"], attempt=row["attempt"], payload=row["payload"],
        created_at=as_utc(row["created_at"]).isoformat(),
    )


async def append_events(cur, lease, intents, reference, *, turn_id=None) -> int:
    """saver 已锁 tasks；计数和事件随检查点一起提交或回滚。"""
    from service.research_events import same_event
    inserted = 0
    for intent in intents:
        event = make_research_event(intent["event"], task_id=lease.task_id,
                                    seq=1, intent_id=intent["intent_id"])
        await cur.execute("SELECT * FROM task_events WHERE task_id=%s AND intent_id=%s",
                          (lease.task_id, event.intent_id))
        existing = await cur.fetchone()
        if existing:
            if not same_event(envelope_from_row(existing), event):
                raise ResearchEventPersistenceError("完成意图与已保存内容冲突")
            continue
        await cur.execute("UPDATE tasks SET next_event_seq=next_event_seq+1, "
                          "updated_at=clock_timestamp() WHERE id=%s RETURNING next_event_seq", (lease.task_id,))
        event.seq = (await cur.fetchone())["next_event_seq"]
        await cur.execute(
            "INSERT INTO task_events (task_id,seq,intent_id,event_type,item_id,parent_item_id,item_type,attempt,payload) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (lease.task_id, event.seq, event.intent_id, event.event_type, event.item_id,
             event.parent_item_id, event.item_type, event.attempt,
             Jsonb({**event.payload, "persistence": reference})),
        )
        inserted += 1
    return inserted


async def read_committed(conn, lease, after_seq, *, limit=500):
    from .checkpointer import shared_connection
    async with shared_connection(conn) as connection:
        async with connection.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT e.* FROM task_events e JOIN tasks t ON t.id=e.task_id "
                "WHERE e.task_id=%s AND t.session_id=%s AND t.user_id=%s "
                "AND e.seq>%s ORDER BY e.seq LIMIT %s",
                (lease.task_id, lease.session_id, lease.user_id, after_seq, limit),
            )
            return [envelope_from_row(row) for row in await cur.fetchall()]


async def read_batch_evidence(root_hash, version):
    """只读当前执行身份所属任务的已提交证据，跨接管保留序号顺序。"""
    sink = _progress_sink.get()
    if sink is None or not sink.recorder.persist:
        return []
    from .checkpointer import shared_connection
    lease = sink.recorder.lease
    async with shared_connection(sink.saver.conn) as connection:
        async with connection.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT e.payload FROM task_events e JOIN tasks t ON t.id=e.task_id "
                "WHERE e.task_id=%s AND t.session_id=%s AND t.user_id=%s "
                "AND t.fencing_token=%s AND t.status='running' "
                "AND e.event_type='content_completed' AND e.item_type='evidence' "
                "AND e.payload->>'root_hash'=%s AND e.payload->>'batch_version'=%s ORDER BY e.seq",
                (lease.task_id, lease.session_id, lease.user_id, lease.fencing_token,
                 root_hash, version),
            )
            return [row["payload"] for row in await cur.fetchall()]


class ProgressSink:
    """等待者留在当前事件循环，图流通过回执编号关联等待者。"""

    def __init__(self, recorder, saver):
        self.recorder = recorder
        self.saver = saver
        self.waiting = {}

    async def wait_for(self, emit, event):
        from service.research_control import get_current_cancellation_token
        intent = str(uuid4())
        receipt = asyncio.get_running_loop().create_future()
        self.waiting[intent] = receipt
        token = get_current_cancellation_token()
        stopped = asyncio.create_task(token.wait()) if token is not None else None
        try:
            emit({**event, "_receipt_intent": intent})
            if stopped is not None:
                await asyncio.wait({receipt, stopped}, return_when=asyncio.FIRST_COMPLETED)
                if stopped.done():
                    check_progress()
            result = await receipt
            check_progress()
            return result
        finally:
            self.waiting.pop(intent, None)
            if stopped is not None:
                stopped.cancel()
                await asyncio.gather(stopped, return_exceptions=True)

    def acknowledge(self, intent, result):
        receipt = self.waiting.get(intent)
        if receipt is not None and not receipt.done():
            receipt.set_result(result)

    def close(self):
        for receipt in self.waiting.values():
            receipt.cancel()
        self.waiting.clear()


def check_progress():
    from service.research_control import get_current_cancellation_token
    from service.任务执行上下文 import check_execution
    check_execution(terminal=False)
    token = get_current_cancellation_token()
    if token is not None and token.is_cancelled():
        if token.failure is not None:
            raise token.failure
        token.raise_if_cancelled()


async def emit_with_receipt(state, event):
    check_progress()
    emit = state.get("_emit_event")
    if emit is None:
        return None
    sink = _progress_sink.get()
    if sink is None:
        # 直接运行图或 Agent 的测试没有持久化消费者。
        if event:
            emit(event)
        return None
    return await sink.wait_for(emit, event)


async def drain_progress(state):
    """等待事件消费者将本阶段先前已排队的进度事件提交到账本。"""
    await emit_with_receipt(state, {})


@contextmanager
def bind_progress_state(state):
    marker = _progress_state.set(state)
    try:
        yield
    finally:
        _progress_state.reset(marker)


async def flush_before_call():
    state = _progress_state.get()
    if state is not None:
        await drain_progress(state)


async def committed_stream(stream, recorder, saver, *, after_seq):
    """提交进度后确认结果，再将数据库中连续的事件序号交给消费者。"""
    from service.任务执行上下文 import database_work
    sink = ProgressSink(recorder, saver)
    queue: asyncio.Queue = asyncio.Queue()

    def notify():
        queue.put_nowait(("committed", None))

    if recorder.persist:
        saver.on_events_committed = notify

    async def pump():
        marker = _progress_sink.set(sink)
        try:
            async with aclosing(stream):
                async for event in stream:
                    await queue.put(("progress", event))
        except (Exception, asyncio.CancelledError) as exc:
            await queue.put(("error", exc))
        else:
            await queue.put(("end", None))
        finally:
            _progress_sink.reset(marker)

    producer = asyncio.create_task(pump())
    try:
        while True:
            kind, value = await queue.get()
            if kind == "progress":
                check_progress()
                event = dict(value)
                receipt = event.pop("_receipt_intent", None)
                intent = event.pop("_progress_intent", None)
                if requires_commit(event) and recorder.persist:
                    raise ResearchEventPersistenceError("完成事件绕过产物事务，拒绝直接发送")
                result = None
                if event:
                    if recorder.persist:
                        result = await database_work(recorder.record, event, intent, progress=True)
                    else:
                        result = recorder.record(event, intent)
                sink.acknowledge(receipt, result)
                if result is not None and not recorder.persist:
                    yield result
            while recorder.persist and (batch := await read_committed(saver.conn, recorder.lease, after_seq)):
                for event in batch:
                    if event.seq != after_seq + 1:
                        raise ResearchEventPersistenceError("已提交事件账本存在序号缺口")
                    after_seq = event.seq
                    yield event
            if kind == "error":
                raise value
            if kind == "end":
                return
    finally:
        sink.close()
        if recorder.persist and saver.on_events_committed is notify:
            saver.on_events_committed = None
        producer.cancel()
        with suppress(asyncio.CancelledError):
            await producer
