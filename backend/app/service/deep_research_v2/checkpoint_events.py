"""将完成通知随执行产物提交，并从已提交账本发送。

节点通知绑定完整 checkpoint，章节通知绑定 task pending write。
事件账本同时作为事务发件箱；不新增另一份待发送状态。
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from service.research_events import (
    ResearchEventEnvelope, ResearchEventPersistenceError, make_research_event,
)

EVENTS_CHANNEL = "checkpoint_events"


def requires_commit(event: dict) -> bool:
    content = event.get("content")
    return event.get("type") in {"section_content", "report_draft", "node_completed"} or (
        event.get("type") == "research_step" and isinstance(content, dict)
        and content.get("status") == "completed"
    )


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


async def committed_stream(stream, recorder, saver, *, after_seq):
    """合并实时进度与事务提交唤醒，始终按账本序号输出。

通知仅负责唤醒；发送前重新读取已提交数据，不依赖通知携带的事件副本。
"""
    if not recorder.persist:
        async for event in stream:
            yield recorder.record(event)
        return

    queue: asyncio.Queue = asyncio.Queue()
    def notify():
        queue.put_nowait(("committed", None))

    saver.on_events_committed = notify

    async def pump():
        try:
            async for event in stream:
                await queue.put(("progress", event))
        except Exception as exc:
            await queue.put(("error", exc))
        else:
            await queue.put(("end", None))

    producer = asyncio.create_task(pump())
    try:
        while True:
            kind, value = await queue.get()
            if kind == "progress":
                if requires_commit(value):
                    raise ResearchEventPersistenceError("完成事件绕过产物事务，拒绝直接发送")
                await asyncio.to_thread(recorder.record, value)
            while batch := await read_committed(saver.conn, recorder.lease, after_seq):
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
        if saver.on_events_committed is notify:
            saver.on_events_committed = None
        producer.cancel()
        with suppress(asyncio.CancelledError):
            await producer
