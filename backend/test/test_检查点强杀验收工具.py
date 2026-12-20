"""只用内存存储、确定性响应和记录函数验证验收工具。"""

import asyncio
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel
import pytest
from sqlalchemy import URL

from eval.scripts import 检查点强杀验收 as acceptance
from service.agent_history import HistoryScope, bind_agent_history
from service.deep_research_v2 import graph, outline_evidence, 调用回放 as replay
from service.deep_research_v2.agents import base
from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver
from service.deep_research_v2.state import create_initial_state
from service.tool_runtime import ToolCallContext, ToolDefinition, ToolRuntime, ToolRuntimeError
from test_智能体独立历史 import CharCounter, MemoryStore, make_agent


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 2}})
    return HistoryScope(MemoryStore(), str(uuid4()), "会话", None, node="write")


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "position"), [("K1", "flush"), ("K2", "delta"),
                                                 ("K3", "返回待存"), ("K4", "结果已存")])
async def test_模型包装在第二次调用的目标边界触发(scope, monkeypatch, code, position):
    order, marks = [], []
    agent = make_agent("LeadWriter")
    monkeypatch.setattr("service.agent_context.prepare_agent_messages", AsyncMock(return_value=[]))
    original_record = base.record_agent_message

    async def record(agent_name, kind, payload, call_id, **kwargs):
        result = await original_record(agent_name, kind, payload, call_id, **kwargs)
        if kind in {"llm_input", "llm_output"}:
            order.append("输入已存" if kind == "llm_input" else "结果已存")
        return result

    async def flush():
        order.append("flush")

    async def delta(text):
        order.append("delta")

    async def request(model, kwargs, on_delta):
        order.append("发送")
        await on_delta("第一段")
        await on_delta("第二段")
        order.append("返回待存")
        return base._Completion("模型结果", "stop", None)

    monkeypatch.setattr(base, "record_agent_message", record)
    monkeypatch.setattr(base, "flush_before_call", flush)
    monkeypatch.setattr(base.BaseAgent, "_request_completion", request)
    point = acceptance.Point(code, "write", 2)
    with ExitStack() as stack:
        injection = acceptance.Injection(point, marks.append, lambda: order.append("强杀"))
        acceptance.install_wrappers(stack, injection, marks.append)
        with bind_agent_history(scope), replay.bind_replay(scope.task_id, "write"):
            await agent.call_llm("系统", "第一项", on_delta=delta)
            first_length = len(order)
            await agent.call_llm("系统", "第二项", on_delta=delta)
    index = order.index("强杀")
    assert index >= first_length
    assert order[index - 1] == position
    assert order.count("强杀") == 1
    target = next(row for row in marks if row["类型"] == "强杀")
    assert target["次数"] == 2 and target["阶段"] == "write"
    saved = (await scope.store.load(scope, agent.name))["messages"]
    assert target["调用"]["调用ID"] == [row["call_id"] for row in saved if row["kind"] == "llm_input"][1]


class ToolArgs(BaseModel):
    name: str


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "position"), [("K5", "flush"), ("K6", "进入工具"),
                                                 ("K7", "返回待存"), ("K8", "结果已存")])
async def test_工具包装看到第二次调用到达对应边界(scope, monkeypatch, code, position):
    from service import tool_runtime
    from service.deep_research_v2 import checkpoint_events

    order, marks = [], []
    original_record = tool_runtime.record_agent_message

    async def record(agent, kind, payload, call_id, **kwargs):
        result = await original_record(agent, kind, payload, call_id, **kwargs)
        if kind in {"tool_input", "tool_output"}:
            order.append("输入已存" if kind == "tool_input" else "结果已存")
        return result

    async def flush():
        order.append("flush")

    async def handle(args, context):
        order.append("进入工具")
        await asyncio.sleep(0)
        order.append("返回待存")
        return args.name

    monkeypatch.setattr(tool_runtime, "record_agent_message", record)
    monkeypatch.setattr(checkpoint_events, "flush_before_call", flush)
    runtime = ToolRuntime()
    definition = ToolDefinition("离线检索", "离线检索", ToolArgs, handle)
    context = ToolCallContext(metadata={"agent_name": "DeepScout"})
    with ExitStack() as stack:
        injection = acceptance.Injection(acceptance.Point(code, "research", 2), marks.append, lambda: order.append("强杀"))
        acceptance.install_wrappers(stack, injection, marks.append)
        with bind_agent_history(scope), replay.bind_replay(scope.task_id, "research"):
            await runtime.execute(definition, {"name": "第一项"}, context)
            first_length = len(order)
            await runtime.execute(definition, {"name": "第二项"}, context)
    index = order.index("强杀")
    assert index >= first_length and order[index - 1] == position
    assert order.count("强杀") == 1
    requests = [row for row in marks if row["类型"] == "请求"]
    assert next(row for row in marks if row["类型"] == "强杀")["调用"]["调用ID"] == requests[1]["调用ID"]


class 模拟强杀(BaseException):
    pass


@pytest.mark.asyncio
async def test_人工工具被中断后使用生产判定拒绝重调(scope):
    async def handle(args, context):
        return args.name

    def kill():
        raise 模拟强杀

    definition = ToolDefinition("原搜索", "原搜索", ToolArgs, handle)
    context = ToolCallContext(metadata={"agent_name": "DeepScout"})
    point = acceptance.Point("K6m", "research", 2)
    runtime, trace = ToolRuntime(), []
    for first in (True, False):
        history = scope if first else replace(scope, invocation_id=str(uuid4()))
        armed = acceptance.Point("K6m", "research", 1) if first else None
        with ExitStack() as stack:
            acceptance.install_wrappers(stack, acceptance.Injection(armed, trace.append, kill),
                                        trace.append, manual_point=point)
            with bind_agent_history(history), replay.bind_replay(scope.task_id, "research"):
                await runtime.execute(definition, {"name": "第一项"}, context)
                with pytest.raises(模拟强杀 if first else ToolRuntimeError) as caught:
                    await runtime.execute(definition, {"name": "第二项"}, context)
                if not first:
                    assert caught.value.code == "result_unknown"
    sent = [row for row in trace if row["类型"] == "请求"]
    assert [row["工具"] for row in sent] == ["原搜索", acceptance.MANUAL]
    assert any(row["类型"] == "人工确认" for row in trace)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["K9", "K10"])
async def test_阶段包装区分返回和检查点提交(monkeypatch, code):
    import langgraph.config

    order = []
    monkeypatch.setattr(langgraph.config, "get_config", lambda: {"metadata": {"langgraph_step": len(order)}})

    def make_node(*args, **kwargs):
        async def node(state):
            order.append("节点返回")
            return state
        return node

    async def aput(*args):
        order.append("事务提交")

    monkeypatch.setattr(graph, "make_node", make_node)
    monkeypatch.setattr(LeaseFencedPostgresSaver, "aput", aput)
    checkpoint = {"id": "新检查点", "channel_values": {"checkpoint_events": [
        {"event": {"item_type": "stage", "type": "item_completed", "item_id": "阶段",
                   "payload": {"node": "write"}}}
    ]}}
    with ExitStack() as stack:
        injection = acceptance.Injection(acceptance.Point(code, "write", 2), lambda _: None,
                                         lambda: order.append("强杀"))
        acceptance.install_wrappers(stack, injection, lambda _: None)
        node = graph.make_node(None, "writing", "write")
        for i in range(2):
            await node({})
            checkpoint["id"] = str(i)
            await LeaseFencedPostgresSaver.aput(None, {}, checkpoint, {}, {"checkpoint_events": str(i)})
    assert order[:2] == ["节点返回", "事务提交"]
    assert order[2:] == (["节点返回", "强杀", "事务提交"] if code == "K9" else ["节点返回", "事务提交", "强杀"])


def test_请求统计区分已落盘重复未完成重调和转人工():
    calls = [
        {"调用ID": "已完成", "执行ID": "一", "记录": "llm_input"},
        {"调用ID": "已完成", "执行ID": "一", "记录": "llm_output"},
        {"调用ID": "重调", "执行ID": "二", "记录": "llm_input"},
        {"调用ID": "人工", "执行ID": "三", "记录": "tool_input"},
    ]
    before = {"历史": calls, "时刻": 3, "工具策略": {"人工": "manual"}}
    requests = [{"类型": "请求", "调用ID": name, "时刻": i}
                for i, name in [(1, "已完成"), (2, "重调"), (4, "重调")]]
    manual = {"类型": "人工确认", "调用ID": "人工", "错误码": "result_unknown", "时刻": 5}
    passing = acceptance.request_metrics([before], [*requests, manual])
    assert passing["重复请求次数"] == 0 and passing["不确定处理比例"] == 1
    after = [{"类型": "请求", "调用ID": name, "时刻": 6} for name in ("已完成", "已完成", "人工")]
    failing = acceptance.request_metrics([before], [*requests[:2], *after])
    assert failing["重复请求按调用"] == {"已完成": 2}
    assert failing["不确定调用数量"] == 2 and failing["不确定处理比例"] == 0
    assert acceptance.request_metrics([], [])["不确定处理比例"] is None


def event(seq, event_type, kind, item, parent=None, **payload):
    return {"task_id": "任务", "seq": seq, "intent_id": str(seq), "event_type": event_type,
            "item_type": kind, "item_id": item, "parent_item_id": parent,
            "payload": {"task_attempt": 2, **payload}, "attempt": 2, "created_at": ""}


def test_账本序号核对拒绝缺口倒序重复与重复意图():
    rows = [event(i, "item_started", "stage", f"阶段{i}") for i in range(1, 4)]
    assert acceptance.sequence_metrics(rows, 3)["通过"]
    for wrong in ([rows[0], rows[2]], rows[::-1], [rows[0], rows[0], rows[2]], [*rows[:2], rows[2] | {"intent_id": "2"}]):
        assert not acceptance.sequence_metrics(wrong, 3)["通过"]


def test_前端用真实归约器重放和判定提示位置():
    running = [event(1, "item_started", "stage", "写作"),
               event(2, "item_started", "section", "章节", "写作"),
               event(3, "item_completed", "notice", "续跑", "写作", message="从断点继续：已复用 1 次模型调用")]
    before = acceptance.frontend_replay(running, "任务")
    assert not acceptance.frontend_metrics(before, running, "completed", 2)["通过"]
    assert {row["id"] for row in before["running"]} == {"写作", "章节"}
    terminal = event(4, "task_completed", "task", "任务", final_report="# 报告", references=[])
    complete = running + [terminal]
    after = acceptance.frontend_replay(complete, "任务")
    assert acceptance.frontend_metrics(after, complete, "completed", 2)["通过"]
    assert not acceptance.frontend_metrics(after | {"running": [{"id": "章节"}]}, complete, "completed", 2)["通过"]
    bad = [*running[:2], running[2] | {"parent_item_id": "章节"}, terminal]
    assert not acceptance.frontend_metrics(acceptance.frontend_replay(bad, "任务"), bad, "completed", 2)["通过"]


def test_真实模式只覆盖写作环境并读取生产配置模型名(monkeypatch):
    from config import llm_config
    monkeypatch.setattr(llm_config, "_config_instance", None)
    monkeypatch.setenv("LLM_MODEL_SCOUT", "部署搜索模型")
    monkeypatch.setenv("LLM_MODEL_WRITER", "部署写作模型")
    for key, value in acceptance.mode_settings("真实").items():
        monkeypatch.setenv(key, value)
    import os
    assert os.environ["RESEARCH_GPT_REASONING_WRITER"] == "xhigh"
    names = acceptance.model_names()
    assert names["writer"] == "gpt-6.2-sol" and names["scout"] == "部署搜索模型"
    assert set(names) == {"architect", "scout", "data_analyst", "writer", "critic", "wizard", "summary",
                          "evidence", "session_task", "fallback"}


def test_评测库命名与正式库护栏离线校验(monkeypatch):
    from eval.runtime import 数据库护栏 as guard
    url = URL.create("postgresql", username="假账号", password="假密码", host="localhost", port=5432,
                     database="industry_assistant_评测_20261220010203")
    assert acceptance.guarded_target(url) == url
    assert acceptance.guarded_target(url.set(database="postgres"), admin=True).database == "postgres"
    monkeypatch.setattr(guard, "正式库", url.database)
    with pytest.raises(guard.ProductionDatabaseError):
        acceptance.guarded_target(url)
    with pytest.raises(acceptance.AcceptanceError):
        acceptance.guarded_target(url.set(database="非评测库"))


@pytest.mark.asyncio
async def test_确定性替身让生产图完成搜索证据写作和审核(monkeypatch, tmp_path):
    from config.llm_config import LLMConfig
    from service.deep_research_v2.checkpoint_events import committed_stream
    from service.research_events import ResearchEventRecorder

    for key, value in acceptance.mode_settings("替身").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("WEB_READER_CACHE_DIR", str(tmp_path / "网页缓存"))
    monkeypatch.setattr("service.agent_context.get_qwen_token_counter", CharCounter)
    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter", CharCounter)
    # 离线图没有真实租约，复用原文档案写入逻辑并将目标放进 pytest 临时目录。
    monkeypatch.setattr(outline_evidence, "save_snapshot", outline_evidence._save_snapshot)
    task_id = str(uuid4())
    recorder = ResearchEventRecorder(task_id=task_id, session_id="会话", persist=False)
    records = []

    async def execute_stage(action, state, phase):
        return await action(state)

    with ExitStack() as stack:
        acceptance.install_wrappers(stack, acceptance.Injection(None, records.append), records.append, substitute=True)
        acceptance.install_substitutes(stack)
        saver = InMemorySaver()
        saver.conn = None
        agents = graph.create_agents(LLMConfig())
        try:
            compiled = graph.build_graph(agents, saver, task_id=task_id, user_id=None, session_id="会话",
                                         execute_stage=execute_stage, history_store=MemoryStore())
            initial = create_initial_state(acceptance.QUESTION, "会话", [], critic_enabled=True)
            initial["citation_verification_config"] = {"scout_facts": False, "report_claims": False}
            cfg = graph.graph_config(task_id)
            stream = compiled.astream(graph.pack_state(initial), cfg, stream_mode="custom", durability="sync")
            async for _ in committed_stream(stream, recorder, saver, after_seq=0):
                pass
            state = (await compiled.aget_state(cfg)).values["research"]
        finally:
            for agent in agents.values():
                await agent.client.close()
    assert state["status"] == "completed" and state["quality_verdict"] == "pass"
    assert len(state["draft_sections"]) == 4 and len(state["references"]) > 0
    assert any(row.get("工具") == "v2_web_search" and row["类型"] == "请求" for row in records)
    assert any(row.get("工具") == "v2_web_fulltext_read" and row["类型"] == "请求" for row in records)


@pytest.mark.asyncio
async def test_真实写作位置等待章节正文增量再触发(scope, monkeypatch):
    from service import gpt_agent

    raw = {"content": "验收章节正文" * 40}
    agent = make_agent("LeadWriter")
    agent.model = "gpt-6.2-sol"
    agent.client.close = AsyncMock()
    agent.client.chat.completions.create.side_effect = lambda **kwargs: acceptance.fake_stream(raw)
    monkeypatch.setattr(gpt_agent, "create_gpt_client", lambda: agent.client)
    monkeypatch.setattr("service.agent_context.prepare_agent_messages", AsyncMock(return_value=[]))
    monkeypatch.setenv("RESEARCH_GPT_REASONING_WRITER", "xhigh")
    order = []
    marks = []

    async def delta(fragment):
        order.append(fragment)

    with ExitStack() as stack:
        point = acceptance.Point("真实写作", "write", 2)
        acceptance.install_wrappers(stack, acceptance.Injection(point, marks.append, lambda: order.append("强杀")),
                                    marks.append)
        with bind_agent_history(scope), replay.bind_replay(scope.task_id, "write"):
            await agent.call_llm(acceptance.CHAPTER_SYSTEM, "第一章", on_delta=delta)
            start = len(order)
            await agent.call_llm(acceptance.CHAPTER_SYSTEM, "第二章", on_delta=delta)
    kill_index = order.index("强杀")
    assert "验收章节正文" in "".join(order[start:kill_index])
    assert order[kill_index + 1:]
    assert agent.client.chat.completions.create.await_args.kwargs["reasoning_effort"] == "xhigh"


def test_真实搜索位置只计提交后已采纳的证据(monkeypatch):
    import langgraph.config
    from service.research_events import ResearchEventRecorder

    async def node(state):
        return state
    monkeypatch.setattr(graph, "make_node", lambda *args, **kwargs: node)
    monkeypatch.setattr(langgraph.config, "get_config", lambda: {"metadata": {"langgraph_step": 2}})
    order = []

    def record(recorder, data):
        order.append(("提交", data["seq"]))
        return SimpleNamespace(**data, to_wire=lambda: data)
    monkeypatch.setattr(ResearchEventRecorder, "record", record)

    with ExitStack() as stack:
        injection = acceptance.Injection(acceptance.Point("真实搜索", "research", 2), lambda _: None,
                                         lambda: order.append(("强杀", None)))
        acceptance.install_wrappers(stack, injection, lambda _: None)
        asyncio.run(graph.make_node(None, "researching", "research")({}))
        for i in range(1, 5):
            data = event(i, "content_completed", "evidence", f"证据{i}", duplicate=i == 1)
            ResearchEventRecorder.record(None, data)
    assert order == [("提交", 1), ("提交", 2), ("提交", 3), ("强杀", None), ("提交", 4)]


def test_构建评测库失败也保存汇总和逐场景结果(monkeypatch, tmp_path):
    import json
    import sys
    from eval.runtime import 评测数据库

    (tmp_path / "eval/data").mkdir(parents=True)
    monkeypatch.setattr(acceptance, "BACKEND", tmp_path)
    monkeypatch.setattr(sys, "argv", ["验收", "--场景", "K1"])
    monkeypatch.setattr(acceptance, "setup_environment", lambda _: object())
    monkeypatch.setattr(acceptance, "model_names", lambda: {"writer": "替身"})

    def fail(target):
        raise ConnectionError("凭据和连接串不得进入汇总")

    monkeypatch.setattr(评测数据库, "create_evaluation_database", fail)
    assert acceptance.main() == 1
    output, = (tmp_path / "eval/data").iterdir()
    result = json.loads((output / "汇总.json").read_text())
    assert result["状态"] == "失败"
    assert result["错误"] == {"类型": "ConnectionError"}
    assert result["数据库"]["清理"] == "创建尚未完成"
    assert json.loads((output / "K1/结果.json").read_text())["状态"] == "尚未执行"


def test_续跑提示必须属于实际接管阶段并先于实时请求():
    from service.research_events import node_item_id

    key = "write:3"
    logical = node_item_id("任务", key)
    rows = [
        event(1, "item_started", "stage", "阶段", logical_id=logical, node="write"),
        event(2, "retrying", "task", "任务"),
        event(3, "item_completed", "notice", "续跑", "阶段", message="从断点继续", reused_llm_calls=1,
              reused_tool_calls=0),
    ]
    crashes = [{"注入": {"注入点": "K2", "阶段": "write", "阶段步": key}}]
    processes = [{"进程": 1, "轮次": 1}, {"进程": 2, "轮次": 2}]
    trace = [{"进程": 2, "阶段步": key, **row} for row in (
        {"类型": "命中", "种类": "llm", "时刻": 6},
        {"类型": "提示提交", "序号": 3, "时刻": 7},
        {"类型": "写入输入前", "时刻": 8},
    )]
    assert acceptance.notice_metrics(rows, crashes, trace, processes)["通过"]
    assert not acceptance.notice_metrics(rows, crashes, [trace[0], trace[1] | {"时刻": 9}, trace[2]],
                                         processes)["通过"]
    invalid = [rows[0] | {"payload": {"logical_id": node_item_id("任务", "write:5")}}, *rows[1:]]
    assert not acceptance.notice_metrics(invalid, crashes, trace, processes)["通过"]


def test_报告结构按实际入稿章节统计并核对已交付引用():
    research = {"outline": [{"id": "甲"}, {"id": "乙"}, {"id": "未入稿"}],
                "draft_sections": {"甲": "甲章", "乙": "乙章"},
                "references": [{"url": "https://example.invalid"}], "final_report": "# 报告"}
    delivery = {"final_report": "# 报告", "references": [{"link": "https://example.invalid"}]}
    result = acceptance.structure_metrics(research, delivery, None, "替身")
    assert result == {"章节数": 2, "章节ID": ["甲", "乙"], "引用数": 1, "通过": True}
    renamed = result | {"章节ID": ["一", "二"]}
    assert not acceptance.structure_metrics(research, delivery, renamed, "替身")["通过"]
    assert acceptance.structure_metrics(research, delivery, renamed | {"引用数": 2}, "真实")["通过"]
    assert not acceptance.structure_metrics(research, delivery, renamed | {"引用数": 3}, "真实")["通过"]
    assert not acceptance.structure_metrics(research, delivery | {"references": []}, result, "替身")["通过"]


@pytest.mark.parametrize(("argv", "codes"), [
    (["--模型", "真实", "--真实端到端"], ["真实端到端"]),
    (["--模型", "真实", "--真实端到端", "--对照"], ["不中断对照", "真实端到端"]),
    (["--模型", "替身", "--场景", "K1"], ["不中断对照", "K1"]),
])
def test_命令行只在要求对照时调度真实对照(monkeypatch, tmp_path, argv, codes):
    import json
    import sys
    from eval.runtime import 评测数据库

    output_root = tmp_path / "eval/data"
    output_root.mkdir(parents=True)
    monkeypatch.setattr(acceptance, "BACKEND", tmp_path)
    monkeypatch.setattr(sys, "argv", ["验收", *argv])
    monkeypatch.setattr(acceptance, "setup_environment", lambda _: object())
    monkeypatch.setattr(acceptance, "model_names", lambda: {"writer": "离线模型"})
    target = URL.create("postgresql", username="假账号", host="localhost",
                        database="industry_assistant_评测_20261220010203")
    monkeypatch.setattr(评测数据库, "create_evaluation_database", lambda _: target)
    monkeypatch.setattr(评测数据库, "export_and_drop_evaluation_database",
                        lambda admin, name, export: export(target))
    monkeypatch.setattr(acceptance, "configure_child_database", lambda _: None)
    monkeypatch.setattr(acceptance, "bind_database", lambda _: SimpleNamespace(dispose=lambda: None))
    control = {"章节数": 1, "引用数": 1}
    ran = []

    def run(args, directory, result, baseline):
        ran.append((result["场景"], baseline))
        result.update(状态="通过", 报告结构=control)

    monkeypatch.setattr(acceptance, "case_run", run)
    assert acceptance.main() == 0
    expected_baselines = [None, control] if len(codes) == 2 else [None]
    assert ran == list(zip(codes, expected_baselines))
    output, = output_root.iterdir()
    assert list(json.loads((output / "汇总.json").read_text())["场景"]) == codes


def test_绝对口径要求有入稿章节引用和一致的交付():
    from service.deep_research_v2.delivery import build_ui_references

    research = {"outline": [{"id": "甲"}], "draft_sections": {"甲": "第一章"},
                "references": [{"url": "https://example.invalid"}], "final_report": "# 报告"}
    delivery = {"final_report": "# 报告", "references": build_ui_references(research)}

    def check(state, event):
        return acceptance.structure_metrics(state, event, None, "真实", absolute=True)

    assert check(research, delivery) == {"章节数": 1, "章节ID": ["甲"], "引用数": 1, "通过": True}
    assert not check(research | {"draft_sections": {}}, delivery)["通过"]
    assert not check(research | {"references": []}, delivery | {"references": []})["通过"]
    assert not check(research, delivery | {"final_report": "# 另一份报告"})["通过"]
    wrong = [delivery["references"][0] | {"link": "https://other.invalid"}]
    assert not check(research, delivery | {"references": wrong})["通过"]


@pytest.mark.parametrize(("status", "compare", "passed"), [
    ("completed", False, True), ("failed", False, False), ("completed", True, False),
])
def test_真实端到端报告检查区分任务终态和是否已取得对照(monkeypatch, tmp_path, status, compare, passed):
    from service.deep_research_v2.delivery import build_ui_references

    research = {"outline": [{"id": "甲"}], "draft_sections": {"甲": "第一章"},
                "references": [{"url": "https://example.invalid"}], "final_report": "# 报告"}
    terminal = event(1, "task_completed" if status == "completed" else "task_failed", "task", "任务",
                     final_report=research["final_report"], references=build_ui_references(research))
    state = {"status": status, "next_event_seq": 1, "attempt": 2, "interrupted_count": 0, "lease_until": None,
             "final_checkpoint_id": "检查点", "已交付回答数": int(status == "completed")}
    monkeypatch.setattr(acceptance, "db_snapshot", lambda _: (state, []))
    monkeypatch.setattr(acceptance, "ledger", lambda _: [terminal])
    monkeypatch.setattr(acceptance, "sse_rows", AsyncMock(return_value=[terminal]))
    read_report = AsyncMock(return_value=research)
    monkeypatch.setattr(acceptance, "final_research", read_report)
    monkeypatch.setattr(acceptance, "frontend_replay",
                        lambda events, task: {"status": status, "running": [], "notices": [],
                                              "lastSeq": 1, "taskAttempt": 2})
    args = acceptance.parser().parse_args(["--模型", "真实", "--真实端到端"] + (["--对照"] if compare else []))
    result = {"任务": {"task_id": "任务"}, "场景": "真实端到端", "强杀": [], "进程": []}
    acceptance.finish_scenario(args, tmp_path, result, None, planned_count=2)
    assert result["检查"]["报告结构"] is passed
    assert result["检查"]["任务终态"] is (status == "completed")
    if not compare:
        assert result["报告结构"]["口径"] == "未跑对照，按绝对口径检查"
    else:
        assert "口径" not in result["报告结构"]
    assert read_report.await_count == int(status == "completed")
