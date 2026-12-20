"""用同一份调用历史重跑阶段，并通过独立消费者校验进度事件账本。"""

import asyncio
import json
import logging
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import UUID, uuid4, uuid5

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from core.time_utils import utc_now
from models.task import Task, TaskEvent
from service import research_events
from service.agent_context import prepare_agent_messages
from service.agent_history import HistoryScope, bind_agent_history, content_hash
from service.config import ServiceConfig
from service.deep_research_v2 import checkpoint_events, 研究流式输出, 调用回放 as replay
from service.deep_research_v2.agents import base
from service.deep_research_v2.agents.writer import LeadWriter
from service.deep_research_v2.graph import GraphState, graph_config, make_node
from service.deep_research_v2.outline_evidence import extract_source, fact_prompt_view
from service.deep_research_v2.state import add_data_points, create_initial_state, normalize_graph_nodes
from service.deep_research_v2.流式JSON提取 import ElementClosed, TextDelta
from service.deep_research_v2.研究流式输出 import DisplayItem, StreamingOutput
from service.summary_history_view import prepare_summary_records
from service.summary_input_context import number_input_context
from service.tool_runtime import ToolCallContext, ToolDefinition, ToolRuntime
from service.verification_trace import PREFIX
from service.任务执行器 import claim_next_task
from test_智能体独立历史 import CharCounter, MemoryStore, make_agent
from test_检查点调用级回放 import ReplayToolArgs, claim, synthesis, writer_state, writer_using_provider
from test_流式步骤4模型调用 import SDKStream, chunk, sdk_stream
from test_流式步骤4证据逐条处理 import Model, encode, material, proposal
from test_空库基线迁移 import migrated_database
from test_阶段3任务事件事务 import assert_sequences, execution


@pytest.mark.asyncio
async def test_分析编号与历史回读能从同一记录完整回放两次(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 3}})
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    monkeypatch.setenv("AGENT_HISTORY_REPLAY", "DeepScout")
    scope = HistoryScope(MemoryStore(), str(uuid4()), "测试会话", None, node="analyze")
    agent = make_agent()
    saved_source = await scope.store.append(
        scope, agent.name, "llm_output", {"content": "原文abcdefghij"}, str(uuid4())
    )
    starting_history = deepcopy(scope.store.data)
    read_ids = []

    async def complete(kwargs, on_delta):
        messages = kwargs["messages"]
        reads = [json.loads(m["content"][len(PREFIX):]) for m in messages if m["content"].startswith(PREFIX)]
        if messages[-1]["content"] == "请回读原文":
            if len(reads) < 2:
                result = {"_history_read": {"source_id": saved_source["source_id"], "start": len(reads), "chars": 4}}
            else:
                read_ids.append([read["read_id"] for read in reads])
                result = {"data_point": {"name": "收入", "value": 12, "id": "模型临时编号"},
                          "node": {"name": "收入"}, "read_ids": read_ids[-1]}
        else:
            result = {"已分析": messages[-1]["content"]}
        return base._Completion(json.dumps(result, ensure_ascii=False), "stop", None)

    agent._request_completion = AsyncMock(side_effect=complete)
    tool = AsyncMock(side_effect=lambda args, _: args.query)
    definition = ToolDefinition("分析输入", "测试工具参数", ReplayToolArgs, tool)

    async def run(current_scope):
        with bind_agent_history(current_scope), replay.bind_replay(scope.task_id, "analyze"):
            result = json.loads(await agent.call_llm("系统", "请回读原文"))
            state = {"data_points": []}
            assert add_data_points(state, [result["data_point"]]) == (1, 0)
            node = normalize_graph_nodes([result["node"]])[0]
            query = "|".join([state["data_points"][0]["id"], node["id"], *result["read_ids"]])
            output = await ToolRuntime().execute(
                definition, {"query": query}, ToolCallContext(metadata={"agent_name": agent.name})
            )
            return (query, await agent.call_llm("系统", output.value)), replay.hits()

    original, initial_hits = await run(scope)
    assert initial_hits == {"llm": 0, "tool": 0}
    assert agent._request_completion.await_count == 4
    tool.assert_awaited_once()
    saved_history = deepcopy(scope.store.data)
    calls = (await scope.store.load(scope, agent.name))["messages"]
    first_call = next(r["call_id"] for r in calls if r["kind"] == "llm_input")
    assert read_ids == [[str(uuid5(UUID(first_call), str(i))) for i in (1, 2)]]
    agent._request_completion.reset_mock()
    tool.reset_mock()
    for _ in range(2):
        assert await run(replace(scope, invocation_id=str(uuid4()))) == (original, {"llm": 2, "tool": 1})
    agent._request_completion.assert_not_awaited()
    tool.assert_not_awaited()
    assert scope.store.data == saved_history

    # 另从仅有原文的历史重建同一调用，实际重新执行回读，验证编号由调用与序号决定。
    fresh_store = MemoryStore()
    fresh_store.data = starting_history
    assert await run(replace(scope, store=fresh_store, invocation_id=str(uuid4()))) == (original, initial_hits)
    assert len(read_ids) == 2 and read_ids[0] == read_ids[1]


def test_内容编号排除临时字段并按占用顺序追加序号():
    first = {"name": "收入", "value": 12, "id": "模型一"}
    other = {"value": 12, "id": "模型二", "name": "收入"}
    state = {"data_points": []}
    add_data_points(state, [first])
    point_id = first["id"]
    state["data_points"] = [{"id": point_id, "name": "其他"}, {"id": point_id + "_2", "name": "第三项"}]
    add_data_points(state, [other])
    assert other["id"] == point_id + "_3"
    assert add_data_points(state, [{"name": "收入", "value": 12}]) == (0, 1)

    node = normalize_graph_nodes([{"name": "实体", "discovered_at": "第一次"}])[0]
    repeated = normalize_graph_nodes(
        [{"name": "实体", "discovered_at": "第二次", "id": "已占用"}],
        known_ids={"已占用", node["id"]},
    )[0]
    assert repeated["id"] == node["id"] + "_2"
    assert repeated["discovered_at"] == "第二次"
    assert normalize_graph_nodes([{"id": "模型给出的有效编号", "name": "其他"}])[0]["id"] == "模型给出的有效编号"


@pytest.mark.asyncio
async def test_模型重试后的完成对象在回放中沿用原编号(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 4}})
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    monkeypatch.setattr(base, "default_agent_max_attempts", lambda: 2)
    scope = HistoryScope(MemoryStore(), str(uuid4()), "会话", None)
    agent = make_agent()
    error = RuntimeError("供应商失败后恢复")
    error.response = SimpleNamespace(headers={"retry-after": "0"})
    agent._request_completion = AsyncMock(side_effect=[
        base._RetryableRequestError(error), base._Completion('{"正文":"重试后的结果"}', "stop", None),
    ])

    async def run(current):
        events = []
        state = {"_emit_event": events.append}

        async def observe(stream, event):
            if isinstance(event, TextDelta):
                child = stream.item.child("evidence", 1)
                await stream.start(event.path, child).buffer.append(event.text)

        with bind_agent_history(current), replay.bind_replay(scope.task_id, "analyze"):
            item = DisplayItem.stage(state, scope.task_id, "analyze")
            stream = StreamingOutput(state, item, "运行", observe, text_paths=(("正文",),))
            await stream.call(agent.call_llm, "系统", "同一请求")
            stream.item.emit(state, "item_completed")
        return events

    original = await run(scope)
    repeated = await run(replace(scope, invocation_id=str(uuid4())))
    assert agent._request_completion.await_count == 2
    assert repeated == original
    assert [event["type"] for event in repeated] == ["item_started", "retrying", "item_started",
                                                     "item_started", "item_completed"]
    retry = repeated[1]
    assert retry["payload"]["next_item_id"] == repeated[3]["parent_item_id"] == repeated[-1]["item_id"]
    assert repeated[-1]["attempt"] == 2


@pytest.mark.asyncio
async def test_GPT直接模型调用只命中流式请求哈希(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 4}})
    scope = HistoryScope(MemoryStore(), str(uuid4()), "会话", None)
    call_id = str(uuid4())
    agent = make_agent(name="LeadWriter")
    agent.model = "gpt-6-astra"
    monkeypatch.setenv("RESEARCH_GPT_REASONING_WRITER", "medium")
    messages = [{"role": "system", "content": "系统"}, {"role": "user", "content": "问题"}]
    old_request = {"model": agent.model, "input": messages, "store": False, "max_output_tokens": 100,
                   "reasoning": {"effort": "medium"}}
    await scope.store.append(scope, agent.name, "llm_response", {
        "request_hash": content_hash(old_request), "content": "旧 Responses 正文",
    }, call_id)
    create = AsyncMock(return_value=sdk_stream("新流式正文"))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
    monkeypatch.setattr(base.gpt_agent, "create_gpt_client", Mock(return_value=client))
    delta = AsyncMock()

    with bind_agent_history(scope), replay.bind_replay(scope.task_id, "write"):
        assert await agent._call_llm_impl("系统", "问题", json_mode=False, max_tokens=100,
                                          history_call_id=call_id, on_delta=delta) == "新流式正文"
        assert replay.hits()["llm"] == 0
        delta.assert_awaited_once_with("新流式正文")
        delta.reset_mock()
        assert await agent._call_llm_impl("系统", "问题", json_mode=False, max_tokens=100,
                                          history_call_id=call_id, on_delta=delta) == "新流式正文"
        assert replay.hits()["llm"] == 1
        delta.assert_not_awaited()

    create.assert_awaited_once()
    rows = (await scope.store.load(scope, agent.name))["messages"]
    logged, = [row["payload"] for row in rows if row["kind"] == "llm_request"]
    assert logged["request"] == create.await_args.kwargs
    assert rows[-1]["payload"]["request_hash"] == logged["request_hash"] == content_hash(logged["request"])
    assert logged["request_hash"] != content_hash(old_request)


@pytest.mark.asyncio
async def test_上下文只保留最新执行并标出未完成的旧调用(monkeypatch):
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    monkeypatch.setenv("AGENT_HISTORY_REPLAY", "DeepScout")
    store = MemoryStore()
    old = HistoryScope(store, str(uuid4()), "会话", None)
    previous = replace(old, invocation_id=str(uuid4()))
    active = replace(old, invocation_id=str(uuid4()))
    agent = make_agent()
    complete, pending, rerun_pending = [str(uuid4()) for _ in range(3)]
    rows = [
        (old, complete, "llm_input", "旧输入被新执行替代"),
        (old, pending, "llm_input", "仍未完成的独立调用"),
        (old, rerun_pending, "llm_input", "旧的已完成输入"),
        (old, rerun_pending, "llm_output", "旧的已完成输出"),
        (previous, complete, "llm_input", "最新已完成输入"),
        (previous, rerun_pending, "llm_input", "最新执行仍未完成"),
        (previous, complete, "llm_output", "最新已完成输出"),
    ]
    for scope, call, kind, content in rows:
        payload = {"content": content}
        if kind == "llm_input":
            payload["request"] = {"model": "仅审计可见的配置模型", "json_mode": True,
                                  "temperature": 0.3, "max_tokens": 1600, "effective_max_tokens": 1000}
        await store.append(scope, agent.name, kind, payload, call)

    messages = await prepare_agent_messages(agent, active, "系统", "本轮", str(uuid4()), 1000)
    assert all("仅审计可见的配置模型" not in message["content"] for message in messages)
    history = json.loads(messages[1]["content"].split("\n", 1)[1])
    assert [(r["call_id"], r["kind"]) for r in history] == [
        (pending, "llm_input"), (complete, "llm_input"),
        (rerun_pending, "llm_input"), (complete, "llm_output"),
    ]
    assert [r["text"].splitlines()[-1] for r in history] == [rows[i][3] for i in (1, 4, 5, 6)]
    assert [r["text"].startswith("[上次执行中断") for r in history] == [True, False, True, False]


@pytest.mark.asyncio
async def test_相同摘要材料复用可回读编号且保留不同片段的身份():
    scope = HistoryScope(MemoryStore(), str(uuid4()), "会话", None)
    agent = make_agent()
    call_id = str(uuid4())
    original = await scope.store.append(scope, agent.name, "llm_output", {"content": "未处理材料"}, str(uuid4()))

    async def run(current, contract):
        processed, _ = await prepare_summary_records(
            agent, current, [original], {original["source_id"]: "只保留本请求使用的材料"}, CharCounter(), call_id
        )
        request = [{"role": "system", "content": "系统"}, {"role": "user", "content": json.dumps({
            "previous_summary": "上轮摘要", "summary_parts": ["相同正文", "相同正文"], "latest_contract": contract,
        })}]
        await number_input_context(request, current, agent.name, call_id, {})
        return processed[0]["source_id"], json.loads(request[1]["content"])

    original_id, original_request = await run(scope, {"主题": "固定"})
    retry = replace(scope, invocation_id=str(uuid4()))
    assert await run(retry, {"主题": "固定"}) == (original_id, original_request)
    assert len(set(original_request["summary_part_source_ids"])) == 2
    _, changed = await run(retry, {"主题": "变化"})
    assert changed["latest_contract_source_id"] != original_request["latest_contract_source_id"]
    persisted = await scope.store.read_source(retry, agent.name, original_request["previous_summary_source_id"])
    assert persisted["payload"]["content"] == "上轮摘要"


def test_抽取时间留在证据记录而不进入请求视图():
    fact = {"id": "fact_1", "extracted_at": "首次",
            "provenance": {"model": "证据模型", "extracted_at": "首次"}, "scope": {"time": "2025年"}}
    prompt_view = fact_prompt_view(fact)
    assert prompt_view == {"id": "fact_1", "provenance": {"model": "证据模型"}, "scope": {"time": "2025年"}}
    assert fact["extracted_at"] == fact["provenance"]["extracted_at"] == "首次"


@pytest.fixture
def 进度账本替身(monkeypatch):
    task_id, session_id, user_id = (str(uuid4()) for _ in range(3))
    now = utc_now()
    task = SimpleNamespace(id=UUID(task_id), session_id=session_id, user_id=user_id, fencing_token=1,
                           status="running", attempt=1, next_event_seq=0, cancel_requested_at=None)
    lease = research_events.TaskLease(task_id, session_id, "替身执行器", 1, now, user_id)
    recorder = research_events.ResearchEventRecorder(task_id=task_id, session_id=session_id, user_id=user_id, lease=lease)
    rows = {}
    db = MagicMock()
    db.scalar.return_value = now

    def add(row):
        row.created_at = now
        rows[row.intent_id] = row

    db.query.return_value.filter.side_effect = lambda _, intent: Mock(first=Mock(return_value=rows.get(intent.right.value)))
    db.add.side_effect = add
    monkeypatch.setattr(research_events, "lock_task", Mock(return_value=task))
    monkeypatch.setattr("core.database.SessionLocal", lambda: db)
    db.__enter__.return_value = db
    monkeypatch.setattr(研究流式输出, "current_task_attempt", lambda: task.attempt)
    monkeypatch.setattr(replay, "current_task_attempt", lambda: task.attempt)
    monkeypatch.setattr("service.deep_research_v2.graph.current_task_attempt", lambda: task.attempt)

    async def read_committed(connection, lease, after_seq):
        return [recorder._from_row(row) for row in rows.values() if row.seq > after_seq]

    monkeypatch.setattr(checkpoint_events, "read_committed", read_committed)
    return task, recorder, rows


def build_progress_graph(action, task, recorder, store, *, saver=None, node="analyze", phase="analyzing"):
    async def execute(run, state, phase):
        state["_attempt"] = task.attempt
        return await asyncio.create_task(run(state))

    if saver is None:
        saver = InMemorySaver()
    saver.conn = None
    builder = StateGraph(GraphState)
    builder.add_node(node, make_node(action, phase, node, task_id=recorder.task_id,
                                    user_id=recorder.user_id, session_id=recorder.session_id,
                                    execute_stage=execute, history_store=store))
    builder.add_edge(START, node)
    builder.add_edge(node, END)
    return builder.compile(checkpointer=saver), saver


@pytest.mark.asyncio
async def test_重跑跳过已提交进度并补写缺失事件随后发布实时增量(进度账本替身, monkeypatch, caplog):
    task, recorder, rows = 进度账本替身
    store = MemoryStore()
    agent = make_agent()
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    payload = '{"rows":[{"正文":"原模型结果"}]}'
    hit_counts = []
    stage_items = []

    async def complete(kwargs, on_delta):
        await on_delta(payload)
        return base._Completion(payload, "stop", None)

    agent._request_completion = AsyncMock(side_effect=complete)
    tool = AsyncMock(return_value="未记录的工具结果")
    definition = ToolDefinition("断点后的工具", "强制首次未命中", ReplayToolArgs, tool)

    async def action(state):
        stage = state["_stage_item"]
        item = stage.child("section", "sec_1")
        stage_items.append((stage.item_id, item.item_id))

        async def observe(stream, event):
            if isinstance(event, TextDelta):
                entry = stream.start(("rows", 0), title="章节正文", announce=False)
                await entry.buffer.append(event.text)
            if isinstance(event, ElementClosed):
                await stream.items[("rows", 0)].buffer.finish()

        # 两个相同类型事件分别占用同一对象的第 1、2 个意图编号。
        await item.durable(state, "item_started", title="准备")
        stream = StreamingOutput(state, item, "发起", observe,
                                 text_paths=(("rows", None, "正文"),), array_paths=(("rows",),))
        await stream.call(agent.call_llm, "系统", "相同调用")
        await item.durable(state, "content_completed", content="原模型结果")
        result = await ToolRuntime().execute(definition, {"query": "实时"},
                                             ToolCallContext(metadata={"agent_name": agent.name}))
        item.emit(state, "content_delta", text=result.value)
        item.emit(state, "content_delta", text=result.value)
        await item.durable(state, "item_completed", content=result.value)
        hit_counts.append(replay.hits())
        return state

    graph, saver = build_progress_graph(action, task, recorder, store)
    config = graph_config(recorder.task_id)
    original_record = recorder.record
    recorded = []

    def record(event, intent_id=None, *, progress=False, replay_intent_id=None):
        assert replay.current_stage_key() is None
        assert not set(event).intersection({"_receipt_intent", "_progress_intent", "_replay_progress_intent"})
        recorded.append((event["type"], intent_id))
        if task.attempt == 1 and event["type"] == "content_completed":
            raise research_events.ResearchEventPersistenceError("结果保存后、完成事件保存前中断")
        return original_record(event, intent_id, progress=progress, replay_intent_id=replay_intent_id)

    monkeypatch.setattr(recorder, "record", record)
    initial = {"research": create_initial_state("离线测试", recorder.session_id, [])}
    caplog.set_level(logging.DEBUG, logger=research_events.__name__)
    with pytest.raises(research_events.ResearchEventPersistenceError, match="完成事件保存前中断"):
        async for _ in checkpoint_events.committed_stream(
            graph.astream(initial, config, stream_mode="custom"), recorder, saver, after_seq=0
        ):
            pass
    assert agent._request_completion.await_count == 1
    tool.assert_not_awaited()
    old_count = task.next_event_seq
    first_recorded = recorded[:]
    recorded.clear()
    task.attempt = 2
    added = [e async for e in checkpoint_events.committed_stream(
        graph.astream(None, config, stream_mode="custom"), recorder, saver, after_seq=old_count
    )]
    assert stage_items[0] == stage_items[1]
    assert hit_counts == [{"llm": 1, "tool": 0}]
    assert [(e.item_type, e.event_type) for e in added] == [
        ("section", "content_completed"), ("notice", "item_completed"),
        ("section", "content_delta"), ("section", "content_delta"), ("section", "item_completed"),
    ]
    assert [e.seq for e in added] == list(range(old_count + 1, old_count + 6))
    assert [e.payload["task_attempt"] for e in added] == [2] * 5
    assert added[1].payload["reused_llm_calls"] == 1
    assert added[1].payload["reused_tool_calls"] == 0
    assert "跳过旧执行已提交的进度事件" in caplog.text
    assert [entry[1] for entry in first_recorded if entry[0] == "item_started"] == [
        entry[1] for entry in recorded if entry[0] == "item_started"
    ]
    assert len({entry[1] for entry in recorded if entry[0] == "item_started"}) == 3
    old_deltas = [row for row in rows.values() if row.event_type == "content_delta" and row.seq <= old_count]
    assert len(old_deltas) == 1
    assert all(UUID(e.intent_id).version == 4 for e in added[2:4])
    assert len({old_deltas[0].intent_id, *(UUID(e.intent_id) for e in added[2:4])}) == 3
    assert not any(key.startswith("_") for e in added for key in e.payload)
    assert agent._request_completion.await_count == 1
    tool.assert_awaited_once()


@pytest.mark.asyncio
async def test_同一阶段先部分命中再全部命中两次提示均入账(进度账本替身, monkeypatch):
    task, recorder, rows = 进度账本替身
    agent = make_agent()
    agent._request_completion = AsyncMock(return_value=base._Completion("模型结果", "stop", None))
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    requests = []
    stages = []

    def notices():
        return [row for row in rows.values() if row.item_type == "notice"]

    async def tool(args, context):
        # 工具执行前，消费者必须已经把本次续跑提示写入账本。
        assert len(notices()) == (0 if task.attempt == 1 else 1)
        requests.append(args.query)
        return args.query

    definition = ToolDefinition("续跑测试工具", "返回原参数", ReplayToolArgs, tool)

    async def action(state):
        stages.append(state["_stage_item"].item_id)
        await agent.call_llm("系统", "模型调用")
        runtime = ToolRuntime()
        context = ToolCallContext(metadata={"agent_name": agent.name})
        with replay.call_scope("测试工具"):
            await runtime.execute(definition, {"query": "已完成的工具"}, context)
            if task.attempt == 1:
                raise RuntimeError("阶段尚未完成")
            await runtime.execute(definition, {"query": "首次实时工具"}, context)
            await runtime.execute(definition, {"query": "第二次实时工具"}, context)
        if task.attempt == 2:
            raise RuntimeError("阶段尚未完成")
        return state

    graph, saver = build_progress_graph(action, task, recorder, MemoryStore())
    config = graph_config(recorder.task_id)
    initial = {"research": create_initial_state("离线测试", recorder.session_id, [])}

    async def run(initial_input):
        stream = graph.astream(initial_input, config, stream_mode="custom", durability="sync")
        return [e async for e in checkpoint_events.committed_stream(
            stream, recorder, saver, after_seq=task.next_event_seq,
        )]

    with pytest.raises(RuntimeError, match="阶段尚未完成"):
        await run(initial)
    assert notices() == []
    task.attempt = 2
    with pytest.raises(RuntimeError, match="阶段尚未完成"):
        await run(None)
    assert len(notices()) == 1
    task.attempt = 3
    added = await run(None)
    assert [(event.item_type, event.event_type) for event in added] == [("notice", "item_completed")]
    partial, complete = notices()
    assert partial.item_id != complete.item_id and partial.intent_id != complete.intent_id
    assert partial.parent_item_id == complete.parent_item_id == stages[0] == stages[1] == stages[2]
    assert partial.payload["task_attempt"] == 2 and complete.payload["task_attempt"] == 3
    assert partial.payload["message"] == "从断点继续：已复用 1 次模型调用、1 次工具调用"
    assert complete.payload["message"] == "从断点继续：已复用 1 次模型调用、3 次工具调用"
    assert (partial.payload["reused_llm_calls"], partial.payload["reused_tool_calls"]) == (1, 1)
    assert (complete.payload["reused_llm_calls"], complete.payload["reused_tool_calls"]) == (1, 3)
    assert requests == ["已完成的工具", "首次实时工具", "第二次实时工具"]
    agent._request_completion.assert_awaited_once()


@pytest.mark.asyncio
async def test_流式中断后接管重调跳过旧开始事件并写入新增量(进度账本替身, monkeypatch):
    task, recorder, rows = 进度账本替身
    store = MemoryStore()
    agent = make_agent()
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    monkeypatch.setattr(ServiceConfig, "get_research_delta_config", staticmethod(
        lambda: {"RESEARCH_DELTA_FLUSH_MS": 100, "RESEARCH_DELTA_FLUSH_CHARS": 1}
    ))
    finished = '{"rows":[{"正文":"接管后的完整正文"}]}'
    hit_counts = []
    child_starts = []

    async def complete(kwargs, on_delta):
        if task.attempt == 1:
            await on_delta('{"rows":[{"正文":"中断前的半截正文')
            await asyncio.Future()  # 等待事件消费者在第一段增量提交后终止图流。
        await on_delta(finished)
        return base._Completion(finished, "stop", None)

    agent._request_completion = AsyncMock(side_effect=complete)

    async def action(state):
        item = state["_stage_item"].child("section", "sec_1")

        async def observe(stream, event):
            if isinstance(event, TextDelta):
                child = stream.item.child("evidence", 1)
                entry = stream.start(("rows", 0), child, title="证据预览")
                await entry.buffer.append(event.text)
            if isinstance(event, ElementClosed):
                entry = stream.items[("rows", 0)]
                await entry.buffer.finish()
                await entry.item.durable(state, "content_completed", content=event.value["正文"])

        stream = StreamingOutput(state, item, "发起", observe,
                                 text_paths=(("rows", None, "正文"),), array_paths=(("rows",),))
        await stream.call(agent.call_llm, "系统", "相同调用")
        hit_counts.append(replay.hits())
        return state

    graph, saver = build_progress_graph(action, task, recorder, store)
    config = graph_config(recorder.task_id)
    original_record = recorder.record

    def record(event, intent_id=None, *, progress=False, replay_intent_id=None):
        saved = original_record(event, intent_id, progress=progress, replay_intent_id=replay_intent_id)
        if event["item_type"] == "evidence" and event["type"] == "item_started":
            child_starts.append((intent_id, event["item_id"], saved))
        if task.attempt == 1 and event["type"] == "content_delta":
            raise research_events.ResearchEventPersistenceError("首段增量提交后中断")
        return saved

    monkeypatch.setattr(recorder, "record", record)
    initial = {"research": create_initial_state("离线测试", recorder.session_id, [])}
    with pytest.raises(research_events.ResearchEventPersistenceError, match="首段增量提交后中断"):
        async for _ in checkpoint_events.committed_stream(
            graph.astream(initial, config, stream_mode="custom"), recorder, saver, after_seq=0
        ):
            pass
    scope = HistoryScope(store, recorder.task_id, recorder.session_id, recorder.user_id)
    history = (await store.load(scope, agent.name))["messages"]
    assert any(r["kind"] == "llm_input" for r in history)
    assert not any(r["kind"] == "llm_output" for r in history)
    old_count = task.next_event_seq
    old_delta = next(row for row in rows.values() if row.event_type == "content_delta")
    assert old_delta.payload["text"] == "中断前的半截正文"

    task.attempt = 2
    added = [event async for event in checkpoint_events.committed_stream(
        graph.astream(None, config, stream_mode="custom"), recorder, saver, after_seq=old_count
    )]
    assert agent._request_completion.await_count == 2
    assert hit_counts == [{"llm": 0, "tool": 0}]
    original_start, repeated_start = child_starts
    assert original_start[:2] == repeated_start[:2]
    assert repeated_start[2] is None
    assert rows[UUID(original_start[0])].payload["title"] == "证据预览"
    assert [(event.item_type, event.event_type) for event in added] == [
        ("evidence", "content_delta"), ("evidence", "content_completed"),
    ]
    assert [event.seq for event in added] == [old_count + 1, old_count + 2]
    delta, completed = added
    assert delta.item_id == completed.item_id == original_start[1]
    assert all(event.payload["task_attempt"] == 2 for event in added)
    assert delta.payload["text"] == "接管后的完整正文"
    assert UUID(delta.intent_id).version == 4 and UUID(delta.intent_id) != old_delta.intent_id
    assert len(rows) == task.next_event_seq == old_count + 2


def test_同次执行重试可复用相同进度事件但拒绝内容冲突(进度账本替身):
    task, recorder, rows = 进度账本替身
    item = DisplayItem("同次执行的章节", "section", None)
    intent = str(uuid4())
    raw = item.event("item_started", title="原标题")
    assert recorder.record(raw, intent, progress=True) == recorder.record(raw, intent, progress=True)
    changed = item.event("item_started", title="不同标题")
    changed["payload"]["task_attempt"] = 0  # 写库方以锁定的任务行确定当前执行次数。
    with pytest.raises(research_events.ResearchEventPersistenceError, match="意图编号与已保存事件内容冲突"):
        recorder.record(changed, intent, progress=True)
    assert len(rows) == task.next_event_seq == 1


@pytest.mark.parametrize("first_attempt", [1, 2], ids=["首轮提交", "接管后首次提交"])
def test_实时重抽相同证据仍写入完成事件而回放跳过(进度账本替身, monkeypatch, first_attempt):
    task, recorder, rows = 进度账本替身
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 3}})
    item = DisplayItem("已完成证据", "evidence", None)

    def mark(extracted_at, *, streamed):
        with replay.bind_replay(recorder.task_id, "research"):
            if streamed:
                delta = item.event("content_delta", text="相同证据")
                with replay.call_scope("发布模型增量"):
                    assert replay.identify_progress_event(delta) == delta
            return replay.identify_progress_event(item.event(
                "content_completed", content="相同证据",
                fact={"extracted_at": extracted_at, "provenance": {"extracted_at": extracted_at}},
            ))

    def submit(marked):
        raw = {key: value for key, value in marked.items() if not key.startswith("_")}
        return recorder.record(raw, marked["_progress_intent"], progress=True,
                               replay_intent_id=marked.get("_replay_progress_intent"))

    task.attempt = first_attempt
    first = mark("首次抽取", streamed=True)
    initial = submit(first)
    assert initial.intent_id == first["_replay_progress_intent"]
    assert submit(mark("首次抽取", streamed=True)) == initial

    task.attempt += 1
    without_delta = mark("只有回放时重新计算的时间", streamed=False)
    assert without_delta["_progress_intent"] == initial.intent_id
    assert submit(without_delta) is None
    regenerated = mark("首次抽取", streamed=True)
    assert regenerated["_progress_intent"] != first["_progress_intent"]
    saved = submit(regenerated)
    assert saved.intent_id == regenerated["_progress_intent"]
    assert (saved.seq, saved.payload["task_attempt"]) == (2, task.attempt)
    assert saved.payload["content"] == initial.payload["content"]
    assert submit(mark("首次抽取", streamed=True)) == saved
    with pytest.raises(research_events.ResearchEventPersistenceError, match="意图编号与已保存事件内容冲突"):
        submit(mark("同次执行的不同时间", streamed=True))

    task.attempt += 1
    assert submit(mark("再回放时重新计算的时间", streamed=False)) is None
    assert len(rows) == task.next_event_seq == 2


@pytest.mark.asyncio
async def test_整批重抽同一条证据在增量之后发布本次完成事件(进度账本替身, monkeypatch):
    task, recorder, rows = 进度账本替身
    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter", CharCounter)

    async def action(state):
        _, source = material()
        proposals = [proposal()] if task.attempt == 1 else [proposal(), proposal(2)]
        await extract_source(Model([encode(proposals)]), state, source)
        if task.attempt == 1:
            raise RuntimeError("只提交第一条证据")
        return state

    graph, saver = build_progress_graph(action, task, recorder, MemoryStore(), node="research", phase="researching")
    config = graph_config(recorder.task_id)

    async def collect(initial):
        stream = graph.astream(initial, config, stream_mode="custom", durability="sync")
        return [event async for event in checkpoint_events.committed_stream(
            stream, recorder, saver, after_seq=task.next_event_seq,
        )]

    state, _ = material()
    with pytest.raises(RuntimeError, match="只提交第一条证据"):
        await collect({"research": state})
    task.attempt = 2
    added = await collect(None)
    done = [row for row in rows.values() if row.item_type == "evidence" and row.event_type == "content_completed"]
    first, repeated, second = done
    assert first.item_id == repeated.item_id != second.item_id
    assert first.intent_id != repeated.intent_id
    assert [row.payload["task_attempt"] for row in done] == [1, 2, 2]
    assert first.payload["content"] == repeated.payload["content"]
    assert first.payload["fact"]["extracted_at"] != repeated.payload["fact"]["extracted_at"]
    assert first.payload["fact"]["provenance"]["extracted_at"] != repeated.payload["fact"]["provenance"]["extracted_at"]
    for completed in (repeated, second):
        assert any(event.event_type == "content_delta" and event.item_id == completed.item_id
                   and event.seq < completed.seq for event in added)


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_model, model", [
    pytest.param("qwen-plus", "qwen-max", id="换模型重生成"),
    pytest.param("qwen-plus", "qwen-plus", id="同模型回放"),
    pytest.param("gpt-6-astra", "gpt-6.1-sol", id="GPT换模型重生成"),
    pytest.param("gpt-6-astra", "gpt-6-astra", id="GPT同模型回放"),
])
async def test_写作恢复后的章节账本正文与最终报告一致(进度账本替身, monkeypatch, tmp_path, initial_model, model):
    task, recorder, rows = 进度账本替身
    store, saver = MemoryStore(), InMemorySaver()
    config = graph_config(recorder.task_id)
    store.find_call = AsyncMock(wraps=store.find_call)
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    requests = []

    async def create_stream(**kwargs):
        system, prompt = [message["content"] for message in kwargs["messages"]]
        request_model = kwargs["model"]
        if "首尾" in system or "主编" in system:
            result = synthesis()
        else:
            chapter = next(f"章节{i}" for i in range(1, 4) if f"标题: 章节{i}\n" in prompt)
            requests.append((request_model, chapter))
            if task.attempt == 1 and chapter == "章节2":
                raise RuntimeError("第二章中断")
            result = {"content": f"{request_model}撰写的{chapter}正文：{claim()['report_quote']}", "claims": [claim()]}
        content = json.dumps(result, ensure_ascii=False)
        split = len(content) // 2
        return SDKStream(chunk(content[:split]), chunk(content[split:]), chunk(finish="stop"))

    def client():
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_stream)), close=AsyncMock())

    monkeypatch.setattr(base.gpt_agent, "create_gpt_client", client)

    def graph_for(request_model):
        writer = LeadWriter.__new__(LeadWriter)
        writer.__dict__.update(vars(make_agent(name="LeadWriter")))
        writer._verify_and_repair_citations = AsyncMock(return_value={"status": "passed"})
        writer.model = request_model
        writer.client = client()
        graph, _ = build_progress_graph(writer.process, task, recorder, store, saver=saver, node="write", phase="writing")
        return graph

    async def collect(graph, initial, after_seq):
        stream = graph.astream(initial, config, stream_mode="custom", durability="sync")
        return [event async for event in checkpoint_events.committed_stream(stream, recorder, saver, after_seq=after_seq)]

    def chapter_completions(events):
        return [event for event in events if event.item_type == "section" and event.event_type == "item_completed"
                and event.payload["section_id"] == "sec_1"]

    with pytest.raises(RuntimeError, match="第二章中断"):
        await collect(graph_for(initial_model), {"research": writer_state()}, 0)
    original, = chapter_completions(rows.values())
    original_call_id = store.find_call.await_args_list[0].args[2]
    assert f"{initial_model}撰写的章节1正文" in original.payload["content"]

    task.attempt = 2
    store.find_call.reset_mock()
    graph = graph_for(model)
    added = await collect(graph, None, task.next_event_seq)
    assert store.find_call.await_args_list[0].args[2] == original_call_id
    resumed = (await graph.aget_state(config)).values["research"]
    if model != initial_model:
        assert requests[2] == (model, "章节1")
        replacement, = chapter_completions(added)
        assert replacement.item_id == original.item_id and str(replacement.intent_id) != str(original.intent_id)
        assert [(event.event_type, event.payload["task_attempt"]) for event in added
                if event.item_id == original.item_id and event.event_type in {"item_started", "item_completed"}] == [
                    ("item_completed", 2),
                ]
        assert any(event.item_id == original.item_id and event.event_type == "content_delta"
                   and event.payload["task_attempt"] == 2 and event.seq < replacement.seq for event in added)
    else:
        assert requests.count((model, "章节1")) == 1
        assert all(event.item_id != original.item_id for event in added)
        replacement = original

    assert replacement.payload["content"] == resumed["draft_sections"]["sec_1"]
    assert replacement.payload["content"] in resumed["final_report"]
    (tmp_path / "写作事件与报告.json").write_text(json.dumps({
        "事件": [recorder._from_row(row).to_wire() for row in rows.values()],
        "章节显示编号": original.item_id, "章节正文": replacement.payload["content"], "最终报告": resumed["final_report"],
    }, ensure_ascii=False), encoding="utf-8")


def test_PostgreSQL_回放跳过或补写并保留实时冲突检查(execution, monkeypatch):
    _, factory, lease, recorder, turn = execution
    item = DisplayItem("离线验收章节", "section", None)
    intent = str(uuid4())
    original = item.event("item_started", title="旧标题")
    changed = item.event("item_started", title="新标题")
    saved = recorder.record(original, intent, progress=True)
    assert (saved.seq, saved.payload["task_attempt"]) == (1, 1)
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 3}})
    completed = item.event("content_completed", content="相同正文")
    with replay.bind_replay(lease.task_id, "research"):
        first_intent = replay.identify_progress_event(completed)["_progress_intent"]
    first = recorder.record(completed, first_intent, progress=True)
    assert (first.seq, first.payload["task_attempt"]) == (2, 1)
    with factory.begin() as db:
        db.get(Task, UUID(lease.task_id)).lease_until = utc_now() - timedelta(seconds=1)
    takeover = claim_next_task("research", "测试主机-2")
    assert takeover.attempt == 2
    new_recorder = research_events.ResearchEventRecorder(
        task_id=lease.task_id, session_id=lease.session_id, user_id=lease.user_id, turn_id=turn, lease=takeover.lease
    )
    with pytest.raises(research_events.TaskLeaseLost):
        recorder.record(changed, intent, progress=True)
    assert new_recorder.record(original, intent, progress=True) is None
    assert new_recorder.record(changed, intent, progress=True) is None
    monkeypatch.setattr(replay, "current_task_attempt", lambda: takeover.attempt)
    delta = new_recorder.record(item.event("content_delta", text="接管新增量"), progress=True)
    assert (delta.seq, delta.payload["task_attempt"]) == (3, 2)
    with replay.bind_replay(lease.task_id, "research"):
        replay.identify_progress_event(item.event("content_delta", text="接管新增量"))
        identified = replay.identify_progress_event(completed)
    live_ids = {"intent_id": identified["_progress_intent"], "replay_intent_id": identified["_replay_progress_intent"]}
    written = new_recorder.record(completed, **live_ids, progress=True)
    assert (written.seq, written.payload["task_attempt"]) == (4, 2)
    assert written.intent_id == identified["_progress_intent"]
    assert new_recorder.record(completed, **live_ids, progress=True) == written
    with pytest.raises(research_events.ResearchEventPersistenceError, match="意图编号与已保存事件内容冲突"):
        new_recorder.record(item.event("content_completed", content="同次执行的不同内容"), **live_ids, progress=True)
    with factory() as db:
        retained = db.query(TaskEvent).filter_by(task_id=UUID(lease.task_id), intent_id=UUID(intent)).one()
        assert (retained.seq, retained.payload["title"], retained.payload["task_attempt"]) == (1, "旧标题", 1)
    assert_sequences(factory, lease.task_id, 4)
