"""智能体显式创建显示对象，模型片段经 JSON 解码与字符合并后进入图事件流。"""

from contextvars import ContextVar
from dataclasses import dataclass, replace

from openai import APIError

from service.research_events import make_item_id, node_item_id
from service.任务执行上下文 import current_task_attempt
from .checkpoint_events import check_progress, emit_with_receipt
from .调用回放 import current_stage_key
from .增量合并 import DeltaBuffer
from .流式JSON提取 import JsonCursor, JsonScanError, extract_json_delta

MODEL_REQUEST_ERRORS = (APIError,)
stage_model_retry = ContextVar("research_stage_model_retry", default=None)


class IncompleteModelOutput(ValueError):
    """模型返回非正常结束原因，保留已显示文字供最终失败或重试事件关联。"""


@dataclass(frozen=True)
class DisplayItem:
    key: str
    item_type: str
    parent_item_id: str | None
    attempt: int = 1

    @property
    def item_id(self):
        return make_item_id(self.item_type, self.key, self.attempt)

    @classmethod
    def root(cls, state, item_type, key):
        stage = state.get("_stage_item")
        if stage is None:
            stage = cls.stage(state, state.get("_task_id", ""), state.get("_node") or "agent")
        return stage.child(item_type, key)

    @classmethod
    def stage(cls, state, task_id, node):
        key = node_item_id(task_id, current_stage_key() or node)
        return cls(key, "stage", f"task:{task_id}")

    def child(self, item_type, key):
        parent = self.item_id
        return DisplayItem(make_item_id(item_type, parent, key), item_type, parent, self.attempt)

    def event(self, event_type, **payload):
        payload["task_attempt"] = current_task_attempt()
        payload["logical_id"] = self.key
        return {
            "type": event_type, "item_id": self.item_id, "item_type": self.item_type,
            "parent_item_id": self.parent_item_id, "attempt": self.attempt, "payload": payload,
        }

    def emit(self, state, event_type, **payload):
        check_progress()
        emit = state.get("_emit_event")
        if event_type in {"item_started", "content_delta", "retrying", "item_failed"}:
            emit = state.get("_emit_live_event", emit)
        if emit is not None:
            emit(self.event(event_type, **payload))

    async def durable(self, state, event_type, **payload):
        return await emit_with_receipt(state, self.event(event_type, **payload))

    def next_attempt(self, state, reason, **payload):
        next_item = replace(self, attempt=self.attempt + 1)
        self.emit(state, "retrying", reason=reason, attempt=next_item.attempt,
                  next_item_id=next_item.item_id, **payload)
        return next_item


def section_metadata(state):
    return {
        section["id"]: {"section_id": section["id"], "index": index,
                        "title": section.get("title") or section["id"]}
        for index, section in enumerate(state.get("outline") or [], 1)
    }


class ItemText:
    def __init__(self, state, item, *, announce=True, display_text=True, **payload):
        self.item = item
        if announce:
            item.emit(state, "item_started", **payload)

        async def emit(text):
            if display_text:
                item.emit(state, "content_delta", text=text)

        self.buffer = DeltaBuffer(emit)


class StreamingOutput:
    """每次请求独立扫描。调用者决定哪些对象已被业务流程采纳。"""

    def __init__(self, state, item, title, handle, *, text_paths, array_paths=(), value_paths=(),
                 abandon=None, **item_metadata):
        self.state, self.item, self.title = state, item, title
        self.handle = handle
        self.abandon = abandon
        self.item_metadata = item_metadata
        self.paths = dict(text_paths=text_paths, array_paths=array_paths, value_paths=value_paths)
        self.reset()

    def reset(self):
        self.cursor = JsonCursor()
        self.raw = ""
        self.scan_failed = False
        self.display_text = True
        self.items = {}
        self.metadata = {}
        self.pending = {}

    def start(self, path, item=None, **payload):
        if path not in self.items:
            self.items[path] = ItemText(self.state, item or self.item, display_text=self.display_text, **payload)
        return self.items[path]

    async def feed(self, text):
        if self.scan_failed:
            return
        self.raw += text
        try:
            self.cursor, events = extract_json_delta(self.raw, self.cursor, **self.paths)
        except JsonScanError as exc:
            events = exc.events
            self.scan_failed = True
        for event in events:
            await self.handle(self, event)

    async def flush(self):
        for item in self.items.values():
            await item.buffer.finish()

    async def cancel(self):
        for item in self.items.values():
            await item.buffer.cancel()

    async def retry(self, reason, **payload):
        await self.flush()
        self.item = self.item.next_attempt(self.state, reason, **payload)
        self.reset()

    async def model_retry(self, attempt, error):
        if self.abandon is not None:
            await self.abandon()
        await self.retry(str(error), model_attempt=attempt)
        self.item.emit(self.state, "item_started", title=self.title, **self.item_metadata)

    async def call(self, call_llm, *args, **kwargs):
        self.item.emit(self.state, "item_started", title=self.title, **self.item_metadata)
        try:
            result = await call_llm(*args, on_delta=self.feed, on_retry=self.model_retry, **kwargs)
            if not self.raw and result:
                # 调用命中回放时直接返回完整正文，用它重建子对象事件，跳过文字增量。
                self.display_text = False
                await self.feed(result)
        except MODEL_REQUEST_ERRORS as exc:
            if self.abandon is not None:
                await self.abandon()
            await self.flush()
            self.fail(str(exc))
            raise
        except IncompleteModelOutput:
            await self.flush()
            raise
        except BaseException:
            await self.cancel()
            raise
        await self.flush()
        return result

    def fail(self, reason):
        self.item.emit(self.state, "item_failed", reason=reason)
