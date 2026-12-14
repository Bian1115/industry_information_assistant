"""任务事件订阅：先按序号补发已入库事件，再轮询新事件；心跳不入库。

订阅只读事件表，与执行器无关：浏览器断开只结束本生成器，不影响任务。
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable, Callable, Optional

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError, TimeoutError as DatabaseTimeoutError

from core.time_utils import utc_now
from models import TaskEvent
from service.config import ServiceConfig
from service.任务执行上下文 import database_work

logger = logging.getLogger(__name__)
TERMINAL_EVENTS = {'task_completed', 'task_failed'}
TERMINAL_STATUSES = {'completed', 'failed', 'cancelled'}
RETRY_MILLISECONDS = 3000


def parse_start(last_event_id: Optional[str], after_seq: Optional[str], last_seq: int) -> int:
    """浏览器自动重连带 Last-Event-ID；手动重连用 after_seq。前者优先。"""
    raw = last_event_id if last_event_id not in (None, '') else after_seq
    if raw in (None, ''):
        return 0
    raw = str(raw).strip()
    if not raw.isdecimal():
        raise ValueError('事件序号必须是非负整数')
    value = int(raw)
    if value > last_seq:
        raise ValueError('事件序号超出该任务已有事件')
    return value


def format_event(event: dict) -> str:
    # 业务事件不写 event 字段：原生 EventSource 只把具名事件交给预先注册的监听器，
    # 事件类型无法预先穷举，统一走 message，由前端按 data.event_type 分发。
    data = json.dumps(event, ensure_ascii=False, separators=(',', ':'), default=str)
    return f"id: {event['seq']}\ndata: {data}\n\n"


def format_heartbeat() -> str:
    # 注释行供代理和浏览器保活；具名事件供前端重新计时。均不带 id，不改变 Last-Event-ID。
    data = json.dumps({'server_time': utc_now().isoformat()})
    return f": heartbeat\n\nevent: heartbeat\ndata: {data}\n\n"


def read_batch(user_id, session_id, task_id, after_seq: int, limit: int) -> dict:
    """一个短事务内：权限 → 任务状态 → 事件。

    终态事件与终态状态在同一事务提交；先读状态再读事件，读到终态时其事件必然可见。
    """
    from service.research_events import replay_events
    from service.任务提交服务 import _factory, _owned
    with _factory()() as db:
        task = _owned(db, user_id, session_id, task_id)
        status = task.status
        rows = db.scalars(select(TaskEvent).where(TaskEvent.task_id == task.id, TaskEvent.seq > after_seq)
                          .order_by(TaskEvent.seq).limit(limit)).all()
        return {'status': status, 'events': list(replay_events(rows))}


async def event_stream(user_id, session_id, task_id, start: int,
                       is_disconnected: Callable[[], Awaitable[bool]], *,
                       config: Optional[dict] = None, clock=time.monotonic):
    cfg = config or ServiceConfig.get_task_stream_config()
    poll, limit = cfg['TASK_STREAM_POLL_SECONDS'], cfg['TASK_STREAM_BATCH_SIZE']
    heartbeat = cfg['TASK_STREAM_HEARTBEAT_SECONDS']
    last, last_sent = start, clock()
    yield f"retry: {RETRY_MILLISECONDS}\n\n"
    try:
        while True:
            if await is_disconnected():
                return
            try:
                batch = await database_work(read_batch, user_id, session_id, task_id, last, limit)
            except HTTPException:
                # 会话或任务已删除（或会话过期）：结束连接，重连时由接口返回 404。
                logger.info('订阅对象已不存在，结束订阅 task=%s', task_id)
                return
            except (DBAPIError, DatabaseTimeoutError):
                logger.warning('订阅读取事件暂时失败，稍后重试 task=%s', task_id, exc_info=True)
                batch = None
            if batch is not None:
                for event in batch['events']:
                    yield format_event(event)
                    last, last_sent = event['seq'], clock()
                    if event['event_type'] in TERMINAL_EVENTS:
                        return
                if not batch['events'] and batch['status'] in TERMINAL_STATUSES:
                    return
                if len(batch['events']) >= limit:
                    continue
            if clock() - last_sent >= heartbeat:
                yield format_heartbeat()
                last_sent = clock()
            await asyncio.sleep(poll)
    finally:
        logger.debug('订阅连接结束 task=%s last_seq=%s', task_id, last)
