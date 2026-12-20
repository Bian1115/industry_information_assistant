# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""研究任务的 task_id 级取消控制。

执行器从数据库读取 cancel_requested_at，本地 asyncio.Event 唤醒模型/工具。
本模块不存储跨进程取消标记，也不清除用户的取消请求。
"""

from __future__ import annotations

import asyncio
import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

_tokens: Dict[str, "ResearchCancellationToken"] = {}
_current_token: contextvars.ContextVar[Optional["ResearchCancellationToken"]] = (
    contextvars.ContextVar("research_cancellation_token", default=None)
)


class ResearchCancelledError(asyncio.CancelledError):
    """带稳定错误码的用户取消异常。"""

    code = "research_cancelled"


@dataclass
class ResearchCancellationToken:
    task_id: str
    session_id: str
    _event: asyncio.Event = field(default_factory=asyncio.Event)

    failure: BaseException | None = None

    def cancel(self, failure: BaseException | None = None) -> None:
        if failure is not None and self.failure is None:
            self.failure = failure
        self._event.set()

    def is_cancelled(self) -> bool:
        if self._event.is_set():
            return True
        return False

    async def wait(self, poll_interval: float = 0.25) -> None:
        while not self.is_cancelled():
            try:
                await asyncio.wait_for(self._event.wait(), timeout=poll_interval)
            except asyncio.TimeoutError:
                continue

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise ResearchCancelledError("研究已被用户取消")


def create_cancellation_token(task_id: str, session_id: str) -> ResearchCancellationToken:
    token = ResearchCancellationToken(task_id=task_id, session_id=session_id)
    _tokens[task_id] = token
    return token


def release_cancellation_token(task_id: str) -> None:
    _tokens.pop(task_id, None)


def is_research_cancelled(task_id: str, session_id=None) -> bool:
    token = get_current_cancellation_token() or _tokens.get(task_id)
    return bool(token and token.task_id == task_id and token.is_cancelled())


def get_current_cancellation_token() -> Optional[ResearchCancellationToken]:
    return _current_token.get()


@contextmanager
def cancellation_context(token: ResearchCancellationToken) -> Iterator[None]:
    marker = _current_token.set(token)
    try:
        yield
    finally:
        try:
            _current_token.reset(marker)
        except ValueError:
            # 异步生成器可能由 Python 在另一个 Context 中执行 aclose（例如
            # wait_for 超时或消费者中断）。ContextVar token 不能跨 Context
            # reset；原 Task 已结束，此处只需清理当前终结器上下文，避免产生
            # “Task exception was never retrieved”并掩盖真正的超时原因。
            if _current_token.get() is token:
                _current_token.set(None)
