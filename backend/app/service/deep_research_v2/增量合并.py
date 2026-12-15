"""一个显示对象持有一个字符缓冲区，并按收到的顺序交给异步回调。"""

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic

from service.config import ServiceConfig


class DeltaBuffer:
    def __init__(
        self,
        emit: Callable[[str], Awaitable[None]],
        *,
        clock=monotonic,
        sleep=asyncio.sleep,
    ):
        config = ServiceConfig.get_research_delta_config()
        self._interval = config["RESEARCH_DELTA_FLUSH_MS"] / 1000
        self._threshold = config["RESEARCH_DELTA_FLUSH_CHARS"]
        self._emit = emit
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._last_flush = None
        self._fragments = []
        self._characters = 0
        self._timer = None
        self._timer_error = None
        self._closed = False

    async def _flush(self):
        if self._fragments:
            text = "".join(self._fragments)
            self._fragments.clear()
            self._characters = 0
            self._last_flush = self._clock()
            await self._emit(text)

    async def _flush_at(self, deadline):
        try:
            # 使用绝对截止时间，覆盖创建定时任务到事件循环开始执行的等待。
            while (delay := deadline - self._clock()) > 0:
                await self._sleep(delay)
            async with self._lock:
                self._timer = None
                await self._flush()
        except Exception as exc:
            # 由调用方在下一次 append 或 finish 时收取定时回调错误。
            self._timer_error = exc

    async def _stop_timer(self):
        if self._timer is not None:
            timer, self._timer = self._timer, None
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

    async def append(self, text: str):
        async with self._lock:
            if self._timer_error is not None:
                raise self._timer_error
            if self._closed:
                raise RuntimeError("当前对象的增量缓冲已结束")
            if not text:
                return
            now = self._clock()
            if self._last_flush is None:
                self._last_flush = now
            self._fragments.append(text)
            self._characters += len(text)
            deadline = self._last_flush + self._interval
            if self._characters >= self._threshold or now >= deadline:
                await self._stop_timer()
                await self._flush()
            elif self._timer is None:
                self._timer = asyncio.create_task(self._flush_at(deadline))

    async def finish(self):
        """对象结束时等待已开始的发送，再发送最后一段。"""
        async with self._lock:
            self._closed = True
            await self._stop_timer()
            if self._timer_error is not None:
                raise self._timer_error
            await self._flush()

    async def cancel(self):
        """等待已开始的发送，取消定时任务并丢弃仍留在内存的文字。"""
        async with self._lock:
            self._closed = True
            await self._stop_timer()
            self._fragments.clear()
            self._characters = 0
