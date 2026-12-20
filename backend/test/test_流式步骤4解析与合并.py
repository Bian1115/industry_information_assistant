"""离线验收逐字符 JSON 提取和按对象合并显示文字。"""

import asyncio
from collections import defaultdict
import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from service.config import ServiceConfig
from service.deep_research_v2.流式JSON提取 import (
    ElementClosed, ElementStarted, JsonCursor, TextDelta, extract_json_delta,
)
from service.deep_research_v2.增量合并 import DeltaBuffer


@pytest.mark.parametrize("width", [1, 2, 7, 10000])
def test_fragments_match_decoded_display_text_and_array_boundaries(width):
    expected = {
        "outlook": "展望",
        "facts": [{"nested": [{"ignore": '}"{'}], "content": '甲{、[]、反斜线\\、引号"\n𠮷', "title": "字段在末尾"},
                  {"content": "乙"}],
        "conclusions": ["字符串条目", {"text": "对象条目"}],
        "outline": [{"description": "描述", "title": "标题"}],
        "content": "章节\r\n正文",
        "executive_summary": "摘要",
    }
    body = json.dumps(expected, ensure_ascii=False).replace("𠮷", r"\ud842\udfb7")
    text = "结果 [提示] 和 {注释}\n```json\n" + body + "\n```\n尾注及 {\"content\":\"不应读取\"}"
    options = {
        "text_paths": (("content",), ("outlook",), ("executive_summary",), ("facts", None, "content"),
                       ("outline", None, "description"), ("conclusions", None), ("conclusions", None, "text")),
        "array_paths": (("facts",), ("outline",), ("conclusions",)),
    }
    cursor, events = JsonCursor(), []
    for end in range(width, len(text) + width, width):
        cursor, new = extract_json_delta(text[:end], cursor, **options)
        events.extend(new)
    assert cursor.done
    found = defaultdict(str)
    for event in events:
        if isinstance(event, TextDelta):
            found[event.path] += event.text
    assert found == {
        ("content",): expected["content"], ("outlook",): expected["outlook"],
        ("executive_summary",): expected["executive_summary"], ("facts", 0, "content"): expected["facts"][0]["content"],
        ("facts", 1, "content"): "乙", ("conclusions", 0): "字符串条目", ("conclusions", 1, "text"): "对象条目",
        ("outline", 0, "description"): "描述",
    }
    boundaries = [event for event in events if not isinstance(event, TextDelta)]
    assert boundaries == [
        event
        for field in ("facts", "conclusions", "outline")
        for index, value in enumerate(expected[field])
        for event in (ElementStarted((field, index)), ElementClosed((field, index), value))
    ]


def test_only_closed_elements_are_complete_and_cursor_is_reusable():
    options = {"array_paths": (("facts",),), "text_paths": (("facts", None, "content"),)}
    partial = '{"facts":[{"content":"第一条"},{"content":"第二条 }'
    cursor, events = extract_json_delta(partial, **options)
    assert events == [
        ElementStarted(("facts", 0)), TextDelta(("facts", 0, "content"), "第一条"),
        ElementClosed(("facts", 0), {"content": "第一条"}),
        ElementStarted(("facts", 1)), TextDelta(("facts", 1, "content"), "第二条 }"),
    ]
    remaining = partial + ' 完"}'
    next_cursor, next_events = extract_json_delta(remaining, cursor, **options)
    assert next_events == [TextDelta(("facts", 1, "content"), " 完"),
                           ElementClosed(("facts", 1), {"content": "第二条 } 完"})]
    assert not next_cursor.done
    assert extract_json_delta(remaining, cursor, **options) == (next_cursor, next_events)
    assert extract_json_delta(remaining, next_cursor, **options) == (next_cursor, [])


def test_scalar_and_nested_elements_close_at_their_boundaries():
    cursor, events = extract_json_delta('[[1,2],true,null,-3.5', array_paths=((), (0,)))
    assert events == [
        ElementStarted((0,)), ElementStarted((0, 0)), ElementClosed((0, 0), 1),
        ElementStarted((0, 1)), ElementClosed((0, 1), 2), ElementClosed((0,), [1, 2]),
        ElementStarted((1,)), ElementClosed((1,), True),
        ElementStarted((2,)), ElementClosed((2,), None), ElementStarted((3,)),
    ]
    cursor, events = extract_json_delta('[[1,2],true,null,-3.5]', cursor, array_paths=((), (0,)))
    assert events == [ElementClosed((3,), -3.5)]
    assert cursor.done


def test_closed_invalid_element_reports_parse_error():
    _, events = extract_json_delta('{"facts":[{"content":"候选",}]}', array_paths=(("facts",),))
    assert events[0] == ElementStarted(("facts", 0))
    assert events[1].path == ("facts", 0)
    assert events[1].value is None
    assert events[1].error


class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.sleepers = []

    def clock(self):
        return self.now

    async def sleep(self, seconds):
        future = asyncio.get_running_loop().create_future()
        self.sleepers.append((self.now + seconds, future))
        await future

    async def advance(self, seconds):
        await asyncio.sleep(0)
        self.now += seconds
        for deadline, future in self.sleepers:
            if deadline <= self.now and not future.done():
                future.set_result(None)
        await asyncio.sleep(0)


@pytest.fixture
def default_delta_settings(monkeypatch):
    monkeypatch.delenv("RESEARCH_DELTA_FLUSH_MS", raising=False)
    monkeypatch.delenv("RESEARCH_DELTA_FLUSH_CHARS", raising=False)


@pytest.mark.asyncio
async def test_timer_fires_during_silence_char_limit_and_finish_preserve_text(default_delta_settings):
    time = FakeTime()
    send = AsyncMock()
    buffer = DeltaBuffer(send, clock=time.clock, sleep=time.sleep)
    parts = ["首段", "还有一段", "中" * 399, "界", "结尾"]
    await buffer.append(parts[0])
    await buffer.append(parts[1])
    await time.advance(0.299)
    send.assert_not_awaited()
    await time.advance(0.001)
    assert send.await_args.args == ("首段还有一段",)
    await buffer.append(parts[2])
    assert send.await_count == 1
    await buffer.append(parts[3])
    assert send.await_args.args == ("中" * 399 + "界",)
    await buffer.append(parts[4])
    await buffer.finish()
    await time.advance(1)
    assert send.await_count == 3
    assert "".join(entry.args[0] for entry in send.await_args_list) == "".join(parts)


@pytest.mark.asyncio
async def test_objects_have_independent_timers_and_cancel_discards_pending_text(default_delta_settings):
    time = FakeTime()
    send_first, send_second = AsyncMock(), AsyncMock()
    first = DeltaBuffer(send_first, clock=time.clock, sleep=time.sleep)
    second = DeltaBuffer(send_second, clock=time.clock, sleep=time.sleep)
    await first.append("待取消")
    await second.append("待输出")
    await time.advance(0.1)
    await first.cancel()
    await time.advance(1)
    await second.finish()
    send_first.assert_not_awaited()
    send_second.assert_awaited_once_with("待输出")
    assert time.sleepers[0][1].cancelled()


@pytest.mark.asyncio
async def test_finish_waits_for_active_timer_send_then_flushes_tail(default_delta_settings):
    time = FakeTime()
    started, release = asyncio.Event(), asyncio.Event()
    pieces = []

    async def send(text):
        if not pieces:
            started.set()
            await release.wait()
        pieces.append(text)

    buffer = DeltaBuffer(send, clock=time.clock, sleep=time.sleep)
    await buffer.append("甲")
    await time.advance(0.3)
    await asyncio.wait_for(started.wait(), 1)
    append = asyncio.create_task(buffer.append("乙"))
    await asyncio.sleep(0)
    finish = asyncio.create_task(buffer.finish())
    release.set()
    await asyncio.wait_for(asyncio.gather(append, finish), 1)
    assert pieces == ["甲", "乙"]


@pytest.mark.parametrize("key", ["RESEARCH_DELTA_FLUSH_MS", "RESEARCH_DELTA_FLUSH_CHARS"])
@pytest.mark.parametrize("invalid", ["0", "-1", "0.5", "true", ""])
def test_delta_settings_require_positive_integers(monkeypatch, default_delta_settings, key, invalid):
    assert ServiceConfig.get_research_delta_config() == {
        "RESEARCH_DELTA_FLUSH_MS": 300, "RESEARCH_DELTA_FLUSH_CHARS": 400,
    }
    monkeypatch.setenv(key, "17")
    assert ServiceConfig.get_research_delta_config()[key] == 17
    monkeypatch.setenv(key, invalid)
    with pytest.raises(ValueError, match=key):
        ServiceConfig.get_research_delta_config()
