"""验证稳定编号、调用回放、进度提交边界及历史索引。"""

import asyncio
import io
import json
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import UUID, uuid4

import pytest
from httpx import Request
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from langgraph.func import task
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import sessionmaker

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "app")]

from core.time_utils import utc_now
from models.agent_history import AgentMessage
from service import research_events
from service.agent_context import REPLAY_KINDS
from service.agent_history import AgentHistoryError, HistoryScope, PostgresAgentHistory, bind_agent_history, content_hash
from service.context_policy import ContextPolicy, SummaryLifecycleSettings
from service.deep_research_v2 import 调用回放 as replay
from service.deep_research_v2.agents import base, scout, wizard
from service.deep_research_v2.agents.writer import LeadWriter
from service.deep_research_v2 import checkpoint_events
from service.deep_research_v2.budget_ledger import bind_runtime_budget
from service.deep_research_v2.graph import GraphState, graph_config, make_node
from service.deep_research_v2.outline_evidence import extract_source
from service.deep_research_v2.state import create_initial_state
from service.summary_lifecycle import summarize_prose_first, pack_prose_summary
from service.tool_runtime import ToolCallContext, ToolDefinition, ToolErrorCode, ToolRisk, ToolRuntime, ToolRuntimeError
from test_空库基线迁移 import migrated_database
from test_智能体独立历史 import CharCounter, MemoryStore, make_agent
from test_流式步骤4证据逐条处理 import encode, material, proposal
from eval.tests.test_Writer章节检查点 import initial_state as writer_state
from eval.tests.test_Writer论断引用结构 import URL, claim, synthesis
from 阶段3测试数据 import seed_task


INDEX = "ix_agent_messages_task_call_kind"
INDEX_COLUMNS = ["task_id", "call_id", "kind"]


@pytest.fixture
def replay_history(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 2}})
    scope = HistoryScope(MemoryStore(), str(uuid4()), "会话", None, contract={"主题": "测试"})
    return scope


@pytest.mark.asyncio
async def test_model_replay_returns_saved_content_without_budget_context_or_callbacks(replay_history, monkeypatch):
    scope = replay_history
    agent = make_agent()
    agent._request_completion = AsyncMock(return_value=base._Completion("已保存的正文", "length", None))
    prepare = AsyncMock(return_value=[])
    flush = AsyncMock()
    monkeypatch.setattr("service.agent_context.prepare_agent_messages", prepare)
    monkeypatch.setattr(base, "flush_before_call", flush)
    with bind_agent_history(scope), replay.bind_replay(scope.task_id, "write"):
        assert await agent.call_llm("系统", "当前请求") == "已保存的正文"
    assert flush.await_count == 2
    before = (await scope.store.load(scope, agent.name))["messages"]
    assert not any(row["kind"] == "llm_response" for row in before)
    agent._request_completion.reset_mock()
    prepare.reset_mock()
    flush.reset_mock()
    agent.last_finish_reason = "stop"
    runtime_budget = SimpleNamespace(reserve=AsyncMock())
    verification_budget = SimpleNamespace(reserve=Mock())
    monkeypatch.setattr("service.verification_budget.current_budget", lambda: verification_budget)
    on_delta, on_retry = AsyncMock(), AsyncMock()
    restarted = replace(scope, invocation_id=str(uuid4()))
    with bind_runtime_budget(runtime_budget, uuid4()), bind_agent_history(restarted), replay.bind_replay(scope.task_id, "write"):
        assert await agent.call_llm("系统", "当前请求", on_delta=on_delta, on_retry=on_retry) == "已保存的正文"
        assert agent.last_finish_reason == "length"
        assert replay.hits() == {"llm": 1, "tool": 0}
    for callback in (agent._request_completion, prepare, flush, on_delta, on_retry, runtime_budget.reserve):
        callback.assert_not_awaited()
    verification_budget.reserve.assert_not_called()
    assert (await scope.store.load(restarted, agent.name))["messages"] == before


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", ["changed_input", "input_only", "different_invocation", "legacy_input"])
async def test_model_reexecutes_when_no_matching_complete_invocation(replay_history, monkeypatch, prior):
    scope = replay_history
    agent = make_agent()
    agent._request_completion = AsyncMock(return_value=base._Completion("新响应", "stop", None))
    monkeypatch.setattr("service.agent_context.prepare_agent_messages", AsyncMock(return_value=[]))
    with replay.bind_replay(scope.task_id, "write"):
        call_id = replay.next_call_id("llm", agent.name)
    payload = {"system": "系统", "content": "旧输入" if prior == "changed_input" else "当前请求",
               "contract": scope.contract}
    if prior != "legacy_input":
        payload["request"] = {"model": agent.model, "json_mode": True, "temperature": 0.3,
                              "max_tokens": 16000, "effective_max_tokens": min(16000, agent._output_limit())}
    await scope.store.append(scope, agent.name, "llm_input", payload, call_id)
    if prior != "input_only":
        output_scope = replace(scope, invocation_id=str(uuid4())) if prior == "different_invocation" else scope
        await scope.store.append(output_scope, agent.name, "llm_output", {"content": "旧响应"}, call_id)

    with bind_agent_history(replace(scope, invocation_id=str(uuid4()))), replay.bind_replay(scope.task_id, "write"):
        assert await agent.call_llm("系统", "当前请求") == "新响应"
        assert replay.hits()["llm"] == 0
    agent._request_completion.assert_awaited_once()
    assert (await scope.store.find_call(scope, agent.name, call_id))["outputs"][-1]["payload"]["content"] == "新响应"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    None, "model", "model_override", "max_tokens", "json_mode", "temperature", "output_limit",
])
async def test_模型请求配置决定是否命中(replay_history, monkeypatch, change):
    scope = replay_history
    agent = make_agent()
    agent._output_limit = Mock(return_value=1000)
    agent._request_completion = AsyncMock(side_effect=[
        base._Completion("已保存响应", "stop", None), base._Completion("重新请求的响应", "stop", None),
    ])
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    options = {"max_tokens": 1600}

    with bind_agent_history(scope), replay.bind_replay(scope.task_id, "write"):
        assert await agent.call_llm("系统", "当前请求", **options) == "已保存响应"
    if change == "model":
        agent.model = "新配置模型"
    elif change == "output_limit":
        agent._output_limit.return_value = 800
    elif change:
        options[change] = {"model_override": "单次指定模型", "max_tokens": 1200,
                           "json_mode": False, "temperature": 0.6}[change]

    restarted = replace(scope, invocation_id=str(uuid4()))
    with bind_agent_history(restarted), replay.bind_replay(scope.task_id, "write"):
        output = await agent.call_llm("系统", "当前请求", **options)
        if change is None:
            assert output == "已保存响应"
            assert replay.hits()["llm"] == 1
            agent._request_completion.assert_awaited_once()
        else:
            assert output == "重新请求的响应"
            assert replay.hits()["llm"] == 0
            assert agent._request_completion.await_count == 2


@pytest.mark.asyncio
async def test_备用模型成功后仍按配置模型命中(replay_history, monkeypatch):
    scope = replay_history
    agent = make_agent()
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    monkeypatch.setattr(base, "default_agent_max_attempts", lambda: 2)
    monkeypatch.setattr(base, "default_fallback_model", lambda: "测试备用模型")
    request_models = []

    async def provider(kwargs, on_delta):
        request_models.append(kwargs["model"])
        if len(request_models) == 1:
            raise base._RetryableRequestError(base.APIConnectionError(request=Request("POST", "https://test.invalid")))
        return base._Completion("备用模型响应", "stop", None)

    agent._request_completion = provider
    monkeypatch.setattr(base.asyncio, "sleep", AsyncMock())
    with bind_agent_history(scope), replay.bind_replay(scope.task_id, "write"):
        assert await agent.call_llm("系统", "当前请求") == "备用模型响应"
    restarted = replace(scope, invocation_id=str(uuid4()))
    with bind_agent_history(restarted), replay.bind_replay(scope.task_id, "write"):
        assert await agent.call_llm("系统", "当前请求") == "备用模型响应"
        assert replay.hits()["llm"] == 1
    assert request_models == [agent.model, "测试备用模型"]


@pytest.mark.asyncio
async def test_nested_summary_number_does_not_shift_following_call_on_replay(replay_history, monkeypatch):
    scope = replay_history
    agent = make_agent()
    agent._request_completion = AsyncMock(return_value=base._Completion("响应", "stop", None))

    async def prepare(*args, **kwargs):
        replay.next_call_id("llm", f"{agent.name}:summary:compress")
        return []

    monkeypatch.setattr("service.agent_context.prepare_agent_messages", prepare)
    for invocation in (scope, replace(scope, invocation_id=str(uuid4()))):
        with bind_agent_history(invocation), replay.bind_replay(scope.task_id, "write"):
            assert await agent.call_llm("系统", "第一次") == "响应"
            assert await agent.call_llm("系统", "第二次") == "响应"
            assert replay.hits()["llm"] == (0 if invocation is scope else 2)
    assert agent._request_completion.await_count == 2


@pytest.mark.asyncio
async def test_summary_pipeline_reuses_direct_response_only_for_identical_request(replay_history, monkeypatch):
    policy = ContextPolicy(group="调用回放", summary_strategy="claimify-v1",
                           semantic_verification=False, summary_lifecycle=SummaryLifecycleSettings())
    scope = replace(replay_history, context_policy=policy.snapshot())
    agent = make_agent()
    prose = "## SESSION INTENT\n继续研究。\n\n## SUMMARY\n研究纳入800人。\n\n## ARTIFACTS\nNone"
    agent._request_completion = AsyncMock(return_value=base._Completion(prose, "stop", None))
    flush = AsyncMock()
    monkeypatch.setattr(base, "flush_before_call", flush)
    monkeypatch.setattr("service.agent_context.scoped_input_budget", lambda *args, **kwargs: 5000)
    row = await scope.store.append(scope, agent.name, "llm_output", {"content": "研究纳入800人。"}, str(uuid4()))

    for invocation, expected_hits in [(scope, 0), (replace(scope, invocation_id=str(uuid4())), 1),
                                      (replace(scope, invocation_id=str(uuid4()), contract={"主题": "更换约束"}), 0)]:
        with bind_agent_history(invocation), replay.bind_replay(scope.task_id, "analyze"):
            result = await summarize_prose_first(agent, invocation, [row], CharCounter())
            assert result == pack_prose_summary(prose)
            assert replay.hits()["llm"] == expected_hits

    assert agent._request_completion.await_count == flush.await_count == 2
    responses = [row for row in (await scope.store.load(scope, agent.name))["messages"] if row["kind"] == "llm_response"]
    assert len(responses) == 2 and responses[0]["call_id"] == responses[1]["call_id"]
    assert len({row["payload"]["request_hash"] for row in responses}) == 2
    assert "llm_response" not in REPLAY_KINDS


class ReplayToolArgs(BaseModel):
    query: str


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", ["complete", "changed_input", "input_only_rerun", "input_only_manual"])
async def test_tool_replay_and_incomplete_call_policies(replay_history, monkeypatch, prior):
    scope = replay_history
    handler = AsyncMock(return_value={"value": "新结果"})
    middleware = SimpleNamespace(before=AsyncMock(), after=AsyncMock(), on_error=AsyncMock())
    flush = AsyncMock()
    monkeypatch.setattr(checkpoint_events, "flush_before_call", flush)
    risk = ToolRisk.WRITE if prior == "input_only_manual" else ToolRisk.READ_ONLY
    definition = ToolDefinition("测试工具", "测试工具", ReplayToolArgs, handler, risk=risk)
    runtime = ToolRuntime([middleware])
    with replay.bind_replay(scope.task_id, "search"):
        call_id = replay.next_call_id("tool", definition.name)
    args = {"query": "当前参数"}
    prior_args = {"query": "旧参数"} if prior == "changed_input" else args
    name = "DeepScout"
    await scope.store.append(scope, name, "tool_input", {"tool_name": definition.name, "arguments": prior_args}, call_id)
    if prior in {"complete", "changed_input"}:
        await scope.store.append(scope, name, "tool_output", {"tool_name": definition.name, "value": {}}, call_id)
    before = await scope.store.load(scope, name)
    context = ToolCallContext(approved=True, metadata={"agent_name": name})

    with bind_agent_history(replace(scope, invocation_id=str(uuid4()))), replay.bind_replay(scope.task_id, "search"):
        if prior == "input_only_manual":
            with pytest.raises(ToolRuntimeError) as error:
                await runtime.execute(definition, args, context)
            assert error.value.code == ToolErrorCode.RESULT_UNKNOWN.value
            assert replay.hits()["tool"] == 0
        else:
            result = await runtime.execute(definition, args, context)
            assert result.call_id == call_id and result.tool_name == definition.name
            if prior == "complete":
                assert result.value == {} and result.duration_ms == 0
                assert replay.hits()["tool"] == 1
            else:
                assert result.value == {"value": "新结果"}
                assert replay.hits()["tool"] == 0

    if prior in {"complete", "input_only_manual"}:
        for callback in (handler, middleware.before, middleware.after, middleware.on_error, flush):
            callback.assert_not_awaited()
        assert await scope.store.load(scope, name) == before
    else:
        handler.assert_awaited_once_with(ReplayToolArgs(**args), context)
        middleware.before.assert_awaited_once()
        middleware.after.assert_awaited_once()
        flush.assert_awaited_once()


def test_web_and_sandbox_tool_replay_policy_defaults_and_overrides():
    tools = scout.DeepScout.__new__(scout.DeepScout)._build_tool_definitions()
    sandbox = wizard.CodeWizard.__new__(wizard.CodeWizard)._build_tool_definitions()["sandbox_execute"]
    assert tools["web_search"].effective_replay_policy() == tools["web_read"].effective_replay_policy() == "rerun"
    assert sandbox.effective_replay_policy() == "manual"
    assert replace(sandbox, replay_policy="rerun").effective_replay_policy() == "rerun"
    assert replace(tools["web_search"], replay_policy="manual").effective_replay_policy() == "manual"


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["model", "summary_model", "tool"])
async def test_progress_commit_failure_prevents_external_call(entry, monkeypatch):
    agent = make_agent()
    agent._request_completion = AsyncMock()
    handler = AsyncMock()
    definition = ToolDefinition("测试工具", "测试工具", ReplayToolArgs, handler)
    reached = Mock()

    async def action(state):
        reached()
        if entry == "tool":
            await ToolRuntime().execute(definition, {"query": "当前参数"})
        elif entry == "summary_model":
            await agent._call_llm_impl("系统", "摘要请求", history_call_id=replay.next_call_id("llm", "摘要"))
        else:
            await agent.call_llm("系统", "当前请求")
        return state

    async def stage(run, state, phase):
        return await run(state)

    task_id = str(uuid4())
    builder = StateGraph(GraphState)
    builder.add_node("plan", make_node(action, "init", "plan", task_id=task_id, user_id=None,
                                       session_id="会话", execute_stage=stage))
    builder.add_edge(START, "plan")
    builder.add_edge("plan", END)
    saver = InMemorySaver()
    graph = builder.compile(checkpointer=saver)
    recorder = SimpleNamespace(
        persist=True, lease=SimpleNamespace(),
        record=Mock(side_effect=research_events.ResearchEventPersistenceError("进度提交失败")),
    )
    monkeypatch.setattr(checkpoint_events, "read_committed", AsyncMock(return_value=[]))
    stream = graph.astream({"research": create_initial_state("测试问题", "会话", [])},
                           graph_config(task_id), stream_mode="custom")
    with pytest.raises(research_events.ResearchEventPersistenceError, match="进度提交失败"):
        async for _ in checkpoint_events.committed_stream(stream, recorder, saver, after_seq=0):
            pass
    reached.assert_called_once()
    agent._request_completion.assert_not_awaited()
    handler.assert_not_awaited()


def test_call_ids_repeat_only_for_the_same_task_node_and_step(monkeypatch):
    def run(task_id, node, step):
        monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": step}})
        with replay.bind_replay(task_id, node) as context:
            assert context.stage_key == f"{node}:{step}"
            return [replay.next_call_id("llm", "DeepScout"), replay.next_call_id("tool", "web_read")]

    task_id = str(uuid4())
    original = run(task_id, "search", 2)
    assert original == run(task_id, "search", 2)
    assert all(UUID(call_id).version == 5 for call_id in original)
    for other in (run(task_id, "search", 3), run(task_id, "analyze", 2), run(str(uuid4()), "search", 2)):
        assert set(original).isdisjoint(other)
    with replay.call_scope("图外调用"):
        first, second = [UUID(replay.next_call_id("llm", "DeepScout")) for _ in range(2)]
    assert first != second and first.version == second.version == 4


@pytest.mark.asyncio
async def test_parallel_scopes_keep_separate_sequences_and_share_hit_counts(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 4}})
    task_id = str(uuid4())

    async def collect(scope):
        with replay.call_scope(scope):
            first = replay.next_call_id("tool", "web_read")
            await asyncio.sleep(0)
            replay.record_hit("tool")
            with replay.call_scope("子任务"):
                nested = replay.next_call_id("llm", "摘要")
                replay.record_hit("llm")
            second = replay.next_call_id("tool", "web_read")
        return first, nested, second

    with replay.bind_replay(task_id, "search"):
        first, second = await asyncio.gather(collect("甲"), collect("乙"))
        assert len(set(first + second)) == 6
        assert replay.hits() == {"llm": 2, "tool": 2}
    with replay.bind_replay(task_id, "search"):
        assert await collect("乙") == second
        assert await collect("甲") == first
    assert replay.hits() == {"llm": 0, "tool": 0}
    assert replay.input_digest({"b": 2, "a": 1}) == content_hash({"a": 1, "b": 2})


@pytest.mark.asyncio
async def test_make_node_rebinds_same_step_after_real_langgraph_failure():
    task_id, session_id = str(uuid4()), str(uuid4())
    observed = []

    async def execute_stage(action, state, phase):
        step = get_config()["metadata"]["langgraph_step"]
        call_id = replay.next_call_id("llm", "测试智能体")
        observed.append((state["_node"], step, call_id))
        return await action(state)

    async def action(state):
        if state["_node"] == "search" and len(observed) == 2:
            raise RuntimeError("模拟节点中断")
        return state

    builder = StateGraph(GraphState)
    for node, phase in [("plan", "init"), ("search", "researching"), ("analyze", "analyzing")]:
        builder.add_node(node, make_node(action, phase, node, task_id=task_id, user_id=None,
                                         session_id=session_id, execute_stage=execute_stage))
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "search")
    builder.add_edge("search", "analyze")
    builder.add_edge("analyze", END)
    flow = builder.compile(checkpointer=InMemorySaver())
    config = graph_config(task_id)
    state = create_initial_state("测试问题", session_id, [])
    with pytest.raises(RuntimeError, match="模拟节点中断"):
        await flow.ainvoke({"research": state}, config)
    assert UUID(replay.next_call_id("llm", "图外")).version == 4
    await flow.ainvoke(None, config)
    assert [(node, step) for node, step, _ in observed] == [
        ("plan", 1), ("search", 2), ("search", 2), ("analyze", 3),
    ]
    assert observed[1] == observed[2]
    assert len({call_id for _, _, call_id in observed}) == 3
    assert all(UUID(call_id).version == 5 for _, _, call_id in observed)


@pytest.fixture
def stage_replay():
    store, saver = MemoryStore(), InMemorySaver()
    store.find_call = AsyncMock(wraps=store.find_call)
    config = graph_config(str(uuid4()))
    hits = []

    async def execute(action, state, phase):
        try:
            return await action(state)
        finally:
            hits.append(replay.hits()["llm"])

    def compile_stage(node, phase, action, *, with_history=True):
        builder = StateGraph(GraphState)
        builder.add_node(node, make_node(
            action, phase, node, task_id=config["configurable"]["thread_id"],
            user_id=None, session_id="测试会话", execute_stage=execute,
            history_store=store if with_history else None,
        ))
        builder.add_edge(START, node)
        builder.add_edge(node, END)
        return builder.compile(checkpointer=saver)

    return SimpleNamespace(store=store, saver=saver, config=config, hits=hits, compile=compile_stage)


def writer_using_provider(provider):
    writer = LeadWriter.__new__(LeadWriter)
    defaults = make_agent(name="LeadWriter")
    writer.__dict__.update(vars(defaults))
    writer._request_completion = provider
    writer._verify_and_repair_citations = AsyncMock(return_value={"status": "passed"})
    return writer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "node,interrupted,first_requests,remaining_requests",
    [
        ("write", "章节3", ["章节1", "章节1", "章节2", "章节3"], ["章节3", "合稿"]),
        ("revise", "章节3", ["章节1", "章节1", "章节2", "章节3"], ["章节3", "修订", "合稿"]),
        ("revise", "合稿", ["章节1", "章节1", "章节2", "章节3", "修订", "合稿"], ["合稿"]),
    ],
    ids=["写作在第三章中断", "修订补写在第三章中断", "修订成功后合稿中断"],
)
async def test_写作与修订重入时逐次复用模型结果(
    monkeypatch, stage_replay, node, interrupted, first_requests, remaining_requests,
):
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    state = writer_state()
    state["quality_review_summary"] = "改善第三章逻辑"
    run = stage_replay
    requests = []
    interrupted_once = False
    revised_text = f"采纳的修订正文。[年度报告]({URL})"

    async def provider(kwargs, on_delta):
        nonlocal interrupted_once
        system, prompt = [message["content"] for message in kwargs["messages"]]
        if "自主修订" in system:
            key = "修订"
            result = {
                "revised_sections": [{"section_id": "sec_3", "content": revised_text, "claims": []}],
                "issue_responses": [{
                    "issue_id": "review_summary", "status": "addressed",
                    "locations": [{"section_id": "sec_3", "revised_quote": revised_text}],
                    "change_description": "调整逻辑", "evidence_summary": "沿用原材料",
                    "remaining_gaps": "无", "acceptance_check": "已定位修订后的正文", "evidence": [],
                }],
            }
        elif "首尾" in system or "主编" in system:
            key, result = "合稿", synthesis()
        else:
            key = next(f"章节{i}" for i in range(1, 4) if f"标题: 章节{i}\n" in prompt)
            result = {"content": f"{key}正文：{claim()['report_quote']}", "claims": [claim()]}
        requests.append(key)
        if key == interrupted and not interrupted_once:
            interrupted_once = True
            raise RuntimeError("模型结果未返回，阶段中断")
        if key == "章节1" and requests.count(key) == 1:
            result = {}
        return base._Completion(json.dumps(result, ensure_ascii=False), "stop", None)

    provider = AsyncMock(side_effect=provider)

    def graph_for(writer):
        if node == "write":
            return run.compile(node, "writing", writer.process)
        return run.compile(node, "revising", writer._revise_report)

    first_writer = writer_using_provider(provider)
    first = graph_for(first_writer)
    with pytest.raises(RuntimeError, match="阶段中断"):
        await first.ainvoke({"research": state}, run.config, durability="sync")
    snapshot = await first.aget_state(run.config)
    assert snapshot.next == (node,)
    assert snapshot.values["research"]["draft_sections"] == {}
    assert requests == first_requests
    lookup = run.store.find_call
    original_ids = [call.args[2] for call in lookup.await_args_list]
    assert len(original_ids) == len(set(original_ids)) == len(first_requests)
    assert first_writer._verify_and_repair_citations.await_count == 0

    requests.clear()
    lookup.reset_mock()
    new_writer = writer_using_provider(provider)
    result = (await graph_for(new_writer).ainvoke(None, run.config, durability="sync"))["research"]
    resumed_ids = [call.args[2] for call in lookup.await_args_list]
    assert resumed_ids[:len(original_ids)] == original_ids
    assert len(resumed_ids) == len(set(resumed_ids)) == (5 if node == "write" else 6)
    assert run.hits == [0, len(original_ids) - 1]
    assert requests == remaining_requests
    assert set(result["draft_sections"]) == {"sec_1", "sec_2", "sec_3"}
    assert result["section_claims"]["sec_1"][0]["claim"] == claim()["claim"]
    if node == "revise":
        assert result["draft_sections"]["sec_3"] == revised_text
        assert result["writer_feedback_responses"][0]["status"] == "addressed"
    new_writer._verify_and_repair_citations.assert_awaited_once()


@pytest.mark.asyncio
async def test_已完成证据批次命中而部分输出的批次整批重抽(monkeypatch, stage_replay):
    run = stage_replay

    class SentenceCounter:
        def count_messages(self, messages):
            return 100 * len(json.loads(messages[-1]["content"])["sentences"])

    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter", SentenceCounter)
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", SentenceCounter)
    monkeypatch.setattr("service.agent_context.scoped_input_budget", lambda *args: 200)
    first_requests, resumed_requests = [], []
    events = []

    def graph_for(requests, interrupted):
        agent = make_agent()

        async def provider(kwargs, on_delta):
            prompt = json.loads(kwargs["messages"][-1]["content"])
            assert "已保留的证据" not in prompt
            numbers = [int(row["id"][1:]) for row in prompt["sentences"]]
            requests.append(numbers)
            if interrupted and numbers == [3, 4]:
                await on_delta(encode([proposal(3)])[:-2] + ",")
                raise RuntimeError("第二批只收到一条证据")
            return base._Completion(encode([proposal(n) for n in numbers]), "stop", None)

        agent._request_completion = AsyncMock(side_effect=provider)

        async def action(state):
            await extract_source(agent, state, state["raw_sources"][0])
            return state

        return run.compile("research", "researching", action)

    state, _ = material()
    first = graph_for(first_requests, True)
    with pytest.raises(RuntimeError, match="只收到一条证据"):
        async for event in first.astream({"research": state}, run.config, stream_mode="custom", durability="sync"):
            events.append(event)
    assert [event["payload"]["content"] for event in events if event["type"] == "content_completed"] == [
        "证据 1", "证据 2", "证据 3",
    ]
    assert (await first.aget_state(run.config)).values["research"]["facts"] == []
    assert first_requests == [[1, 2], [3, 4]]
    lookup = run.store.find_call
    first_ids = [call.args[2] for call in lookup.await_args_list]
    assert len(set(first_ids)) == 2
    assert not (await lookup(*lookup.await_args_list[-1].args))["outputs"]
    lookup.reset_mock()

    result = (await graph_for(resumed_requests, False).ainvoke(
        None, run.config, durability="sync",
    ))["research"]
    assert [call.args[2] for call in lookup.await_args_list] == first_ids
    assert resumed_requests == [[3, 4]]
    assert run.hits == [0, 1]
    assert [fact["selected_sentence_ids"] for fact in result["facts"]] == [[f"s{n:06}"] for n in range(1, 5)]
    assert [metric["status"] for metric in result["evidence_extraction_metrics"]] == ["completed", "completed"]


@pytest.mark.asyncio
async def test_旧任务返回值仍在待写入记录时从写作入口重跑(stage_replay, monkeypatch):
    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter", CharCounter)
    run = stage_replay

    @task
    async def old_section(section_id):
        return {"version": 1, "section_id": section_id, "content": "旧检查点里的正文",
                "claims": [], "checkpoint_events": []}

    async def stopped_writer(state):
        for section in state["outline"][:2]:
            await old_section(section["id"])
        raise RuntimeError("旧版写作节点中断")

    state = writer_state()
    old = run.compile("write", "writing", stopped_writer, with_history=False)
    with pytest.raises(RuntimeError, match="旧版写作节点中断"):
        await old.ainvoke({"research": state}, run.config, durability="sync")
    checkpoint = await run.saver.aget_tuple(run.config)
    assert sorted(value["section_id"] for _, channel, value in checkpoint.pending_writes if channel == "__return__") == [
        "sec_1", "sec_2",
    ]
    assert checkpoint.checkpoint["channel_values"]["research"]["draft_sections"] == {}

    body = {"content": f"重写的正文。[年度报告]({URL})", "claims": []}
    provider = AsyncMock(side_effect=[
        base._Completion(json.dumps(response, ensure_ascii=False), "stop", None)
        for response in [body, body, body, synthesis([])]
    ])
    writer = writer_using_provider(provider)
    result = (await run.compile("write", "writing", writer.process, with_history=False).ainvoke(
        None, run.config, durability="sync",
    ))["research"]
    assert provider.await_count == 4
    assert result["draft_sections"] == {section["id"]: body["content"] for section in state["outline"]}
    assert result["phase"] == "reviewing"


@pytest.fixture
def offline_history(monkeypatch):
    sessions = MagicMock()
    db = sessions.begin.return_value.__enter__.return_value
    store = PostgresAgentHistory(sessions)
    scope = HistoryScope(store, str(uuid4()), str(uuid4()), str(uuid4()), fencing_token=1)
    run = SimpleNamespace(user_id=scope.user_id, session_id=scope.session_id, fencing_token=1, status="running")
    monkeypatch.setattr(research_events, "lock_task", Mock(return_value=run))
    context = SimpleNamespace(id=uuid4())
    return store, scope, db, context


@pytest.mark.asyncio
@pytest.mark.parametrize(("input_kind", "result_kind", "group"), [
    ("llm_input", "llm_output", "outputs"),
    (None, "llm_response", "outputs"),
    ("tool_input", None, None),
    ("tool_input", "tool_error", "errors"),
])
async def test_find_call_groups_input_output_and_error(offline_history, input_kind, result_kind, group):
    store, scope, db, context = offline_history
    call_id = uuid4()
    invocation_id = UUID(scope.invocation_id)
    expected = {"inputs": [], "outputs": [], "errors": []}
    rows = []
    for kind, bucket in [(input_kind, "inputs"), (result_kind, group)]:
        if kind is not None:
            payload = {"内容": kind}
            digest = content_hash(payload)
            rows.append((kind, invocation_id, payload, digest))
            expected[bucket].append({"invocation_id": str(invocation_id), "payload": payload, "content_hash": digest})
    db.execute.side_effect = [Mock(**{"scalar_one_or_none.return_value": context}), rows]
    assert await store.find_call(scope, "DeepScout", call_id) == expected

    context_query, call_query = [call.args[0] for call in db.execute.call_args_list]
    dialect = postgresql.dialect()
    assert set(context_query.compile(dialect=dialect).params.values()) == {UUID(scope.task_id), "DeepScout", "main"}
    compiled = call_query.compile(dialect=dialect)
    assert "ORDER BY agent_messages.seq" in str(compiled)
    assert set(compiled.params["kind_1"]) == {
        "llm_input", "llm_output", "llm_response", "llm_error", "tool_input", "tool_output", "tool_error",
    }
    assert {compiled.params[key] for key in ("task_id_1", "call_id_1", "context_id_1")} == {
        UUID(scope.task_id), call_id, context.id,
    }


@pytest.mark.asyncio
async def test_find_call_rejects_wrong_owner_session_and_lease_before_query(offline_history):
    store, scope, db, _ = offline_history
    for denied in [replace(scope, user_id=str(uuid4())), replace(scope, session_id=str(uuid4()))]:
        with pytest.raises(PermissionError):
            await store.find_call(denied, "DeepScout", uuid4())
    with pytest.raises(AgentHistoryError, match="租约"):
        await store.find_call(replace(scope, fencing_token=2), "DeepScout", uuid4())
    db.execute.assert_not_called()


@pytest.mark.asyncio
async def test_find_call_missing_context_does_not_create_one(offline_history):
    store, scope, db, _ = offline_history
    db.execute.return_value.scalar_one_or_none.return_value = None
    assert await store.find_call(scope, "DeepScout", uuid4()) == {"inputs": [], "outputs": [], "errors": []}
    db.execute.assert_called_once()
    assert isinstance(db.execute.call_args.args[0], sa.sql.Select)


@pytest.mark.asyncio
async def test_find_call_reads_only_matching_records_in_temporary_postgres(migrated_database):
    engine, _ = migrated_database
    sessions = sessionmaker(bind=engine)
    store = PostgresAgentHistory(sessions)
    with sessions.begin() as db:
        task = seed_task(db, status="running", owner_id="测试执行器", fencing_token=1,
                         lease_until=utc_now() + timedelta(minutes=5))
        scope = HistoryScope(store, str(task.id), str(task.session_id), str(task.user_id), fencing_token=1)
        other_task = seed_task(db, session_id=task.session_id, user_id=task.user_id, status="running",
                               owner_id="测试执行器", fencing_token=1, lease_until=task.lease_until)
        other_scope = replace(scope, task_id=str(other_task.id))

    complete, pending, failed, direct = (str(uuid4()) for _ in range(4))
    retry = replace(scope, invocation_id=str(uuid4()))
    expected = {}
    for attempt, agent, kind, call_id, value in [
        (scope, "DeepScout", "llm_input", complete, "请求"),
        (scope, "DeepScout", "llm_request", complete, "供应商请求审计"),
        (scope, "DeepScout", "llm_error", complete, "第一次调用失败"),
        (retry, "DeepScout", "llm_input", complete, "重试请求"),
        (retry, "DeepScout", "llm_output", complete, "结果"),
        (scope, "DeepScout", "tool_input", pending, "等待返回"),
        (scope, "DeepScout", "tool_input", failed, "工具请求"),
        (scope, "DeepScout", "tool_error", failed, "工具失败"),
        (scope, "DeepScout", "llm_response", direct, "摘要供应商结果"),
        (scope, "LeadWriter", "llm_output", complete, "另一智能体"),
        (replace(scope, context_key="其他子任务"), "DeepScout", "llm_output", complete, "另一子任务"),
    ]:
        row = await store.append(attempt, agent, kind, {"内容": value}, call_id)
        expected[value] = {key: row[key] for key in ("invocation_id", "payload", "content_hash")}

    assert await store.find_call(retry, "DeepScout", complete) == {
        "inputs": [expected["请求"], expected["重试请求"]], "outputs": [expected["结果"]],
        "errors": [expected["第一次调用失败"]],
    }
    assert await store.find_call(scope, "DeepScout", pending) == {
        "inputs": [expected["等待返回"]], "outputs": [], "errors": [],
    }
    assert await store.find_call(scope, "DeepScout", failed) == {
        "inputs": [expected["工具请求"]], "outputs": [], "errors": [expected["工具失败"]],
    }
    assert await store.find_call(scope, "DeepScout", direct) == {
        "inputs": [], "outputs": [expected["摘要供应商结果"]], "errors": [],
    }
    assert await store.find_call(other_scope, "DeepScout", complete) == {"inputs": [], "outputs": [], "errors": []}
    for denied in [replace(scope, user_id=str(uuid4())), replace(scope, session_id=str(uuid4()))]:
        with pytest.raises(PermissionError):
            await store.find_call(denied, "DeepScout", complete)
    with pytest.raises(AgentHistoryError, match="租约"):
        await store.find_call(replace(scope, fencing_token=2), "DeepScout", complete)


def test_index_migration_generates_postgresql_upgrade_and_downgrade_sql():
    script = ScriptDirectory(str(BACKEND / "alembic"))
    migration = script.get_revision("20261218_0002").module
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="postgresql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        migration.upgrade()
        migration.downgrade()
    assert output.getvalue().split() == (
        f"CREATE INDEX {INDEX} ON agent_messages (task_id, call_id, kind); DROP INDEX {INDEX};"
    ).split()
    index = next(index for index in AgentMessage.__table__.indexes if index.name == INDEX)
    assert list(index.columns.keys()) == INDEX_COLUMNS


def test_index_upgrade_and_downgrade_in_temporary_postgres(migrated_database):
    engine, config = migrated_database

    def indexes():
        return {index["name"]: index["column_names"] for index in sa.inspect(engine).get_indexes("agent_messages")}

    assert indexes()[INDEX] == INDEX_COLUMNS
    command.downgrade(config, "20261204_0001")
    try:
        assert INDEX not in indexes()
        assert indexes()["ix_agent_messages_task_id"] == ["task_id"]
    finally:
        command.upgrade(config, "head")
    assert indexes()[INDEX] == INDEX_COLUMNS
