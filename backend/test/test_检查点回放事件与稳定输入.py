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
from service.agent_history import HistoryScope, bind_agent_history
from service.config import ServiceConfig
from service.deep_research_v2 import checkpoint_events, 研究流式输出, 调用回放 as replay
from service.deep_research_v2.agents import base
from service.deep_research_v2.graph import GraphState, graph_config, make_node
from service.deep_research_v2.outline_evidence import fact_prompt_view
from service.deep_research_v2.state import add_data_points, create_initial_state, normalize_graph_nodes
from service.deep_research_v2.流式JSON提取 import ElementClosed, TextDelta
from service.deep_research_v2.研究流式输出 import DisplayItem, StreamingOutput
from service.summary_history_view import prepare_summary_records
from service.summary_input_context import number_input_context
from service.tool_runtime import ToolCallContext, ToolDefinition, ToolRuntime
from service.verification_trace import PREFIX
from service.任务执行器 import claim_next_task
from test_智能体独立历史 import CharCounter, MemoryStore, make_agent
from test_检查点调用级回放 import ReplayToolArgs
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
        await store.append(scope, agent.name, kind, {"content": content}, call)

    messages = await prepare_agent_messages(agent, active, "系统", "本轮", str(uuid4()), 1000)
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

    async def read_committed(connection, lease, after_seq):
        return [recorder._from_row(row) for row in rows.values() if row.seq > after_seq]

    monkeypatch.setattr(checkpoint_events, "read_committed", read_committed)
    return task, recorder, rows


def build_progress_graph(action, task, recorder, store):
    async def execute(run, state, phase):
        state["_attempt"] = task.attempt
        return await asyncio.create_task(run(state))

    saver = InMemorySaver()
    saver.conn = None
    builder = StateGraph(GraphState)
    builder.add_node("analyze", make_node(action, "analyzing", "analyze", task_id=recorder.task_id,
                                          user_id=recorder.user_id, session_id=recorder.session_id,
                                          execute_stage=execute, history_store=store))
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", END)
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
                entry = stream.start(("rows", 0), title=f"执行器 {task.attempt}", announce=False)
                await entry.buffer.append(event.text)
            if isinstance(event, ElementClosed):
                await stream.items[("rows", 0)].buffer.finish()

        # 两个相同类型事件分别占用同一对象的第 1、2 个意图编号。
        await item.durable(state, "item_started", title=f"准备 {task.attempt}")
        stream = StreamingOutput(state, item, f"发起 {task.attempt}", observe,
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

    def record(event, intent_id=None, *, progress=False):
        assert replay.current_stage_key() is None
        assert not set(event).intersection({"_receipt_intent", "_progress_intent"})
        recorded.append((event["type"], intent_id))
        if task.attempt == 1 and event["type"] == "content_completed":
            raise research_events.ResearchEventPersistenceError("结果保存后、完成事件保存前中断")
        return original_record(event, intent_id, progress=progress)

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
    assert [e.event_type for e in added] == ["content_completed", "content_delta", "content_delta", "item_completed"]
    assert [e.seq for e in added] == list(range(old_count + 1, old_count + 5))
    assert [e.payload["task_attempt"] for e in added] == [2] * 4
    assert "跳过旧执行已提交的进度事件" in caplog.text
    assert [entry[1] for entry in first_recorded if entry[0] == "item_started"] == [
        entry[1] for entry in recorded if entry[0] == "item_started"
    ]
    assert len({entry[1] for entry in recorded if entry[0] == "item_started"}) == 3
    old_deltas = [row for row in rows.values() if row.event_type == "content_delta" and row.seq <= old_count]
    assert len(old_deltas) == 1
    assert all(UUID(e.intent_id).version == 4 for e in added[1:3])
    assert len({old_deltas[0].intent_id, *(UUID(e.intent_id) for e in added[1:3])}) == 3
    assert not any(key.startswith("_") for e in added for key in e.payload)
    assert agent._request_completion.await_count == 1
    tool.assert_awaited_once()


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
                entry = stream.start(("rows", 0), child, title=f"第 {task.attempt} 次执行的预览")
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

    def record(event, intent_id=None, *, progress=False):
        saved = original_record(event, intent_id, progress=progress)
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
    assert rows[UUID(original_start[0])].payload["title"] == "第 1 次执行的预览"
    assert [event.event_type for event in added] == ["content_delta", "content_completed"]
    assert [event.seq for event in added] == [old_count + 1, old_count + 2]
    assert all(event.item_id == original_start[1] and event.payload["task_attempt"] == 2 for event in added)
    assert added[0].payload["text"] == "接管后的完整正文"
    assert UUID(added[0].intent_id).version == 4 and UUID(added[0].intent_id) != old_delta.intent_id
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


def test_PostgreSQL_回放跳过或补写并保留实时冲突检查(execution):
    _, factory, lease, recorder, turn = execution
    item = DisplayItem("离线验收章节", "section", None)
    intent = str(uuid4())
    original = item.event("item_started", title="旧标题")
    changed = item.event("item_started", title="新标题")
    saved = recorder.record(original, intent, progress=True)
    assert (saved.seq, saved.payload["task_attempt"]) == (1, 1)
    with factory.begin() as db:
        db.get(Task, UUID(lease.task_id)).lease_until = utc_now() - timedelta(seconds=1)
    takeover = claim_next_task("research", "测试主机-2")
    assert takeover.attempt == 2
    new_recorder = research_events.ResearchEventRecorder(
        task_id=lease.task_id, session_id=lease.session_id, user_id=lease.user_id, turn_id=turn, lease=takeover.lease
    )
    with pytest.raises(research_events.TaskLeaseLost):
        recorder.record(changed, intent, progress=True)
    assert new_recorder.record(changed, intent, progress=True) is None
    delta = new_recorder.record(item.event("content_delta", text="接管新增量"), progress=True)
    assert (delta.seq, delta.payload["task_attempt"]) == (2, 2)
    completed_intent = str(uuid4())
    completed = item.event("content_completed", content="接管完成")
    assert new_recorder.record(completed, completed_intent, progress=True).seq == 3
    with pytest.raises(research_events.ResearchEventPersistenceError, match="意图编号与已保存事件内容冲突"):
        new_recorder.record(item.event("content_completed", content="同次执行的不同内容"), completed_intent, progress=True)
    with factory() as db:
        retained = db.query(TaskEvent).filter_by(task_id=UUID(lease.task_id), intent_id=UUID(intent)).one()
        assert (retained.seq, retained.payload["title"], retained.payload["task_attempt"]) == (1, "旧标题", 1)
    assert_sequences(factory, lease.task_id, 3)
