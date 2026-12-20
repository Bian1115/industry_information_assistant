"""用离线 SDK 流替身验收研究模型调用和资源回收。"""

import asyncio
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, call

import httpx
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from service.deep_research_v2.agents import base
from service.deep_research_v2.budget_ledger import bind_runtime_budget
from service.deep_research_v2.流式JSON提取 import TextDelta
from service.deep_research_v2.研究流式输出 import DisplayItem, StreamingOutput
from service.research_control import ResearchCancellationToken, ResearchCancelledError, cancellation_context
from service.research_events import TaskLeaseLost
from service.任务执行上下文 import TaskExecution, bind_execution


def chunk(content=None, finish=None, *, usage=None, empty_choices=False, refusal=None):
    return NS(choices=[] if empty_choices else [NS(delta=NS(content=content, refusal=refusal), finish_reason=finish)],
              usage=usage)


class SDKStream:
    def __init__(self, *steps):
        self.steps = steps
        self.close = AsyncMock()

    async def __aiter__(self):
        for step in self.steps:
            if isinstance(step, BaseException):
                raise step
            if callable(step):
                await step()
            else:
                yield step


def sdk_stream(content, usage=None, finish="stop"):
    chunks = [chunk(content, finish)]
    if usage is not None:
        chunks.append(chunk(usage=usage, empty_choices=True))
    return SDKStream(*chunks)


class Agent(base.BaseAgent):
    async def process(self, state):
        return state


@pytest.fixture
def isolated_model(monkeypatch):
    agent = Agent.__new__(Agent)
    agent.name = "模型调用测试"
    agent.model = "测试主模型"
    agent.logger = logging.getLogger("test.研究模型流")
    agent.llm_call_count = agent.llm_total_tokens = 0
    create = AsyncMock()
    agent.client = NS(chat=NS(completions=NS(create=create)))
    trace = Mock()
    monkeypatch.setattr(base, "record_llm_call", trace)
    monkeypatch.setattr(base, "flush_pending", Mock())
    monkeypatch.setattr(base, "default_agent_max_attempts", lambda: 2)
    monkeypatch.setattr(base, "default_fallback_model", lambda: "测试备用模型")
    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter",
                        lambda: NS(count_messages=lambda _: 30))
    return agent, create, trace


@pytest.fixture
def gpt_client(monkeypatch):
    client = NS(chat=NS(completions=NS(create=AsyncMock())), close=AsyncMock())
    monkeypatch.setattr(base.gpt_agent, "create_gpt_client", Mock(return_value=client))
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("with_callback", [False, True])
async def test_complete_text_finish_and_tail_usage_match_full_response(isolated_model, monkeypatch, with_callback):
    agent, create, trace = isolated_model
    usage = NS(prompt_tokens=30, completion_tokens=10, total_tokens=40)
    reference = NS(choices=[NS(message=NS(content='{"content":"甲乙"}'), finish_reason="length")], usage=usage)
    stream = SDKStream(chunk('{"content":"甲'), chunk('乙"}'), chunk(finish="length"),
                       chunk(usage=usage, empty_choices=True))
    create.return_value = stream
    record = AsyncMock()
    monkeypatch.setattr(base, "record_agent_message", record)
    ledger = NS(reserve=Mock(return_value={}), complete=Mock())
    monkeypatch.setattr("service.verification_budget.current_budget", lambda: ledger)
    runtime = NS(reserve=AsyncMock(return_value="运行预算凭据"), complete=AsyncMock())
    callback = AsyncMock() if with_callback else None
    with bind_runtime_budget(runtime, "物理尝试"):
        result = await agent._call_llm_impl("系统", "问题", history_call_id="历史调用",
                                            max_tokens=100, on_delta=callback)
    assert result == reference.choices[0].message.content
    assert agent.last_finish_reason == reference.choices[0].finish_reason
    assert agent.llm_call_count == 1
    assert agent.llm_total_tokens == reference.usage.total_tokens
    assert create.await_args.kwargs["stream"] is True
    assert create.await_args.kwargs["stream_options"] == {"include_usage": True}
    ledger.reserve.assert_called_once_with(agent.model, 30, 100)
    ledger.complete.assert_called_once_with({"call_id": "历史调用", "attempt": 1}, vars(usage))
    runtime.reserve.assert_awaited_once_with("物理尝试", agent.model, 130)
    runtime.complete.assert_awaited_once_with("物理尝试", "运行预算凭据", vars(usage))
    stream.close.assert_awaited_once()
    assert [entry.args[1] for entry in record.await_args_list] == ["llm_request", "llm_usage"]
    assert record.await_args_list[1].args[2]["usage"] == vars(usage)
    trace.assert_called_once()
    assert trace.call_args.kwargs["success"] is True
    assert trace.call_args.kwargs["defer_parse"] is True
    assert trace.call_args.kwargs["usage"] is usage
    assert trace.call_args.kwargs["output"] == result
    if callback:
        assert callback.await_args_list == [call('{"content":"甲'), call('乙"}')]


@pytest.mark.asyncio
async def test_missing_usage_is_logged_and_settled_as_unknown(isolated_model, caplog):
    agent, create, trace = isolated_model
    create.return_value = sdk_stream("正文")
    runtime = NS(reserve=AsyncMock(return_value="未知用量"), complete=AsyncMock())
    with bind_runtime_budget(runtime, "尝试"):
        assert await agent.call_llm("系统", "问题", json_mode=False) == "正文"
    runtime.complete.assert_awaited_once_with("尝试", "未知用量", None)
    assert agent.llm_total_tokens == 0
    assert trace.call_args.kwargs["usage"] is None
    assert "按未知用量结算" in caplog.text


@pytest.mark.asyncio
async def test_retry_switch_precedes_new_fragments_after_transient_read_error(isolated_model, monkeypatch):
    agent, create, trace = isolated_model
    first = SDKStream(chunk("旧尝试", finish="length"), httpx.ReadError("模拟网络中断"))
    second = sdk_stream("新尝试", NS(prompt_tokens=30, completion_tokens=5, total_tokens=35))
    create.side_effect = [first, second]
    record = AsyncMock()
    monkeypatch.setattr(base, "record_agent_message", record)
    monkeypatch.setattr(base.asyncio, "sleep", AsyncMock())
    history = []

    async def on_delta(text):
        history.append(("片段", text))

    async def on_retry(attempt, error):
        first.close.assert_awaited_once()
        assert isinstance(error, APIConnectionError)
        history.append(("切换", attempt))

    runtime = NS(reserve=AsyncMock(side_effect=["旧预留", "新预留"]), complete=AsyncMock())
    with bind_runtime_budget(runtime, "尝试"):
        assert await agent._call_llm_impl("系统", "问题", history_call_id="本轮",
                                          on_delta=on_delta, on_retry=on_retry) == "新尝试"
    assert history == [("片段", "旧尝试"), ("切换", 2), ("片段", "新尝试")]
    assert [entry.kwargs["model"] for entry in create.await_args_list] == [agent.model, "测试备用模型"]
    assert agent.last_finish_reason == "stop"
    assert agent.llm_total_tokens == 35
    assert [entry.args[1] for entry in record.await_args_list] == [
        "llm_request", "llm_attempt_error", "llm_request", "llm_usage",
    ]
    assert record.await_args_list[1].args[2]["error_type"] == "APIConnectionError"
    assert runtime.complete.await_args_list == [
        call("尝试", "旧预留", None),
        call("尝试", "新预留", {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}),
    ]
    assert [entry.kwargs["success"] for entry in trace.call_args_list] == [False, True]
    second.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_source", ["callback", "parser"])
async def test_callback_and_parser_errors_do_not_enter_provider_retry(isolated_model, monkeypatch, failure_source):
    agent, create, trace = isolated_model
    callback = AsyncMock()
    if failure_source == "callback":
        error = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        callback.side_effect = error
        stream = sdk_stream("候选")
    else:
        error = json.JSONDecodeError("模拟流解码失败", "", 0)
        stream = SDKStream(error)
    create.return_value = stream
    record = AsyncMock()
    monkeypatch.setattr(base, "record_agent_message", record)
    with pytest.raises(type(error)) as captured:
        await agent._call_llm_impl("系统", "问题", history_call_id="本轮", on_delta=callback)
    assert captured.value is error
    create.assert_awaited_once()
    stream.close.assert_awaited_once()
    assert [entry.args[1] for entry in record.await_args_list] == ["llm_request"]
    trace.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason, model", [
    pytest.param("cancelled", None, id="cancelled"),
    pytest.param("lost", None, id="lost"),
    pytest.param("shutdown", None, id="shutdown"),
    pytest.param("outer", None, id="outer"),
    pytest.param("stage_budget", None, id="stage_budget"),
    pytest.param("cancelled", "gpt-6-astra", id="GPT取消"),
])
async def test_silent_stream_closes_and_waiters_exit_within_one_second(isolated_model, reason, model, gpt_client):
    agent, create, _ = isolated_model
    if model:
        agent.model = model
        create = gpt_client.chat.completions.create
    waiting, exited, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def stall():
        waiting.set()
        try:
            await asyncio.Future()
        finally:
            exited.set()

    stream = SDKStream(chunk("首段"), stall)
    stream.close.side_effect = closed.set
    create.return_value = stream
    token = ResearchCancellationToken("任务", "会话")
    execution = TaskExecution(lease=None, attempt=1, token=token)
    stage_failure = RuntimeError("阶段超预算")
    expected = {
        "cancelled": ResearchCancelledError, "lost": TaskLeaseLost, "shutdown": TaskLeaseLost,
        "outer": asyncio.CancelledError, "stage_budget": RuntimeError,
    }
    callback = AsyncMock()
    runtime = NS(reserve=AsyncMock(return_value="预留"), complete=AsyncMock())
    with bind_execution(execution), cancellation_context(token), bind_runtime_budget(runtime, "尝试"):
        task = asyncio.create_task(agent.call_llm("系统", "问题", on_delta=callback))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            async with asyncio.timeout(1):
                if reason == "outer":
                    task.cancel()
                elif reason == "stage_budget":
                    token.cancel(stage_failure)
                else:
                    execution.stop(reason)
                await closed.wait()
                with pytest.raises(expected[reason]) as captured:
                    await task
                if reason == "stage_budget":
                    assert captured.value is stage_failure
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert exited.is_set()
    stream.close.assert_awaited_once()
    create.assert_awaited_once()
    callback.assert_awaited_once_with("首段")
    runtime.complete.assert_awaited_once_with("尝试", "预留", None)
    assert gpt_client.close.await_count == int(model is not None)


@pytest.mark.asyncio
async def test_chunk_deadline_uses_read_timeout_and_retries(isolated_model, monkeypatch):
    agent, create, trace = isolated_model

    async def stall():
        await asyncio.Future()

    first = SDKStream(stall)
    create.side_effect = [first, sdk_stream("继续")]
    monkeypatch.setattr(base, "default_timeout", lambda: NS(read=0.01))
    monkeypatch.setattr(base.asyncio, "sleep", AsyncMock())
    assert await agent.call_llm("系统", "问题") == "继续"
    assert isinstance(trace.call_args_list[0].kwargs["error"], APITimeoutError)
    first.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_outer_cancel_does_not_interrupt_stream_close_started_by_token(isolated_model):
    agent, create, _ = isolated_model
    reading, closing, release_close = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def stall():
        reading.set()
        await asyncio.Future()

    async def close():
        closing.set()
        await release_close.wait()

    stream = SDKStream(stall)
    stream.close.side_effect = close
    create.return_value = stream
    token = ResearchCancellationToken("任务", "会话")
    with cancellation_context(token):
        task = asyncio.create_task(agent.call_llm("系统", "问题"))
        try:
            await asyncio.wait_for(reading.wait(), 1)
            token.cancel()
            await asyncio.wait_for(closing.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release_close.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        finally:
            release_close.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_sdk_decodes_sse_in_memory(isolated_model):
    agent, _, _ = isolated_model
    requested = []

    def handler(request):
        requested.append(json.loads(request.content))
        frames = [
            {"choices": [{"index": 0, "delta": {"content": "正文"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}},
        ]
        body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    async with AsyncOpenAI(api_key="test-only", base_url="https://example.invalid/v1",
                           http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))) as client:
        agent.client = client
        assert await agent.call_llm("系统", "问题") == "正文"
    assert requested[0]["stream"] is True
    assert requested[0]["stream_options"] == {"include_usage": True}
    assert agent.last_finish_reason == "stop"
    assert agent.llm_total_tokens == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("name, setting, value, expected", [
    ("DeepScout", "SCOUT", None, "low"),
    ("DeepScout", "SCOUT", "", "low"),
    ("DeepScout", "SCOUT", "high", "high"),
    ("LeadWriter", "WRITER", None, "medium"),
    ("LeadWriter", "WRITER", "", "medium"),
    ("LeadWriter", "WRITER", "xhigh", "xhigh"),
], ids=["Scout未设置", "Scout空值", "Scout配置", "Writer未设置", "Writer空值", "Writer配置"])
async def test_GPT流式增量及实际请求参数(isolated_model, monkeypatch, gpt_client, name, setting, value, expected):
    agent, create, trace = isolated_model
    agent.name = name
    monkeypatch.setenv("RESEARCH_GPT_REASONING_SCOUT", "low")
    monkeypatch.setenv("RESEARCH_GPT_REASONING_WRITER", "medium")
    key = f"RESEARCH_GPT_REASONING_{setting}"
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    usage = NS(prompt_tokens=12, completion_tokens=24, total_tokens=36,
               completion_tokens_details=NS(reasoning_tokens=18))
    stream = SDKStream(chunk('{"正文":"甲'), chunk('乙"}'), chunk(finish="stop"),
                       chunk(usage=usage, empty_choices=True))
    gpt_client.chat.completions.create.return_value = stream
    delta, retry = AsyncMock(), AsyncMock()
    assert await agent.call_llm("系统", "问题", max_tokens=100, model_override="gpt-6-astra",
                                on_delta=delta, on_retry=retry) == '{"正文":"甲乙"}'
    assert agent.last_finish_reason == "stop"
    assert agent.llm_total_tokens == 36
    assert trace.call_args.kwargs["usage"].completion_tokens == 24
    gpt_client.chat.completions.create.assert_awaited_once_with(
        model="gpt-6-astra", messages=[{"role": "system", "content": "系统"}, {"role": "user", "content": "问题"}],
        stream=True, stream_options={"include_usage": True}, max_completion_tokens=100,
        reasoning_effort=expected, response_format={"type": "json_object"}, store=False,
    )
    stream.close.assert_awaited_once()
    gpt_client.close.assert_awaited_once()
    create.assert_not_awaited()
    assert delta.await_args_list == [call('{"正文":"甲'), call('乙"}')]
    retry.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["none", "max", "invalid"])
async def test_GPT非法推理强度在创建客户端前报错(isolated_model, monkeypatch, gpt_client, effort):
    agent, create, _ = isolated_model
    agent.name = "DeepScout"
    monkeypatch.setenv("RESEARCH_GPT_REASONING_SCOUT", effort)
    with pytest.raises(ValueError, match=rf"RESEARCH_GPT_REASONING_SCOUT={effort!r} 无效"):
        await agent.call_llm("系统", "问题", model_override="gpt-6-astra")
    base.gpt_agent.create_gpt_client.assert_not_called()
    gpt_client.chat.completions.create.assert_not_awaited()
    create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks, error", [
    ([chunk("被截断的正文"), chunk(finish="length")], "GPT响应未完整完成：length"),
    ([chunk("缺少结束块的正文")], "GPT响应未完整完成：None"),
    ([chunk(refusal="拒绝原因"), chunk(finish="stop")], "GPT拒绝生成"),
    ([chunk(""), chunk(finish="stop")], "GPT未返回正文"),
], ids=["截断", "缺少结束原因", "拒答", "空正文"])
async def test_GPT流式检查拒绝无效正文(isolated_model, gpt_client, chunks, error):
    agent, _, _ = isolated_model
    stream = SDKStream(*chunks)
    gpt_client.chat.completions.create.return_value = stream
    retry = AsyncMock()
    with pytest.raises(ValueError, match=error) as failure:
        await agent.call_llm("系统", "问题", model_override="gpt-6-astra", on_retry=retry)
    assert type(failure.value) is ValueError
    retry.assert_not_awaited()
    stream.close.assert_awaited_once()
    gpt_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_GPT块间超时发出重试事件并保持原模型(isolated_model, monkeypatch, gpt_client):
    agent, fallback_create, trace = isolated_model
    agent.model = "gpt-6-astra"

    async def stall():
        await asyncio.Future()

    first = SDKStream(chunk('{"正文":"旧正文'), stall)
    second = sdk_stream('{"正文":"新正文"}')
    gpt_create = gpt_client.chat.completions.create
    gpt_create.side_effect = [first, second]
    monkeypatch.setattr(base, "default_timeout", lambda: NS(read=0.01))
    monkeypatch.setattr(base.asyncio, "sleep", AsyncMock())
    events = []

    async def observe(output, event):
        if isinstance(event, TextDelta):
            await output.start(event.path, announce=False).buffer.append(event.text)

    output = StreamingOutput({"_emit_event": events.append}, DisplayItem("写作", "section", None),
                             "写作", observe, text_paths=(("正文",),))
    assert await output.call(agent.call_llm, "系统", "问题") == '{"正文":"新正文"}'
    assert [event["type"] for event in events] == [
        "item_started", "content_delta", "retrying", "item_started", "content_delta",
    ]
    _, old_delta, retry, restarted, new_delta = events
    assert retry["item_id"] == old_delta["item_id"]
    assert retry["payload"]["next_item_id"] == restarted["item_id"] == new_delta["item_id"]
    assert retry["payload"]["model_attempt"] == 2
    assert new_delta["payload"]["text"] == "新正文"
    assert [request.kwargs["model"] for request in gpt_create.await_args_list] == [agent.model, agent.model]
    assert isinstance(trace.call_args_list[0].kwargs["error"], APITimeoutError)
    first.close.assert_awaited_once()
    second.close.assert_awaited_once()
    assert gpt_client.close.await_count == 2
    fallback_create.assert_not_awaited()
