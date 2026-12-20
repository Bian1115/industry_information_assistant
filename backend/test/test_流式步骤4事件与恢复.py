"""事件信封、原始增量、采纳结果，以及显式开启的 PostgreSQL 恢复/订阅验收。"""
import asyncio
from collections import defaultdict
from contextlib import aclosing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError
from sqlalchemy import select

from test_流式步骤4证据逐条处理 import Model, encode, material, proposal
from test_流式步骤4模型调用 import SDKStream, chunk
from test_流式步骤3任务接口 import api, business, sse  # noqa: F401 复用真实 HTTP 夹具
from test_阶段4任务提交 import submission  # noqa: F401 夹具
from test_空库基线迁移 import migrated_database  # noqa: F401 夹具

from models import Task, TaskEvent
from service import 任务执行器 as worker
from service.deep_research_v2.agents.architect import ChiefArchitect
from service.deep_research_v2.agents.scout import DeepScout
from service.deep_research_v2.agents.writer import LeadWriter
from service.deep_research_v2.checkpoint_events import committed_stream
from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver, build_pool
from service.deep_research_v2.graph import GraphState, graph_config, make_node, pack_state
from service.deep_research_v2.outline_evidence import extract_source
from service.deep_research_v2.state import create_initial_state
from service.deep_research_v2.研究流式输出 import DisplayItem
from service.research_control import ResearchCancellationToken, ResearchCancelledError, cancellation_context
from service.research_events import ResearchEventPersistenceError, ResearchEventRecorder, TaskLease, finish_task
from service.任务执行上下文 import TaskExecution, bind_execution


PG = pytest.mark.skipif(os.getenv("STAGE3_POSTGRES") != "1" or not os.getenv("STAGE2_POSTGRES_ADMIN_URL"),
                        reason="需显式开启隔离 PostgreSQL 并提供 postgres 管理连接")


def writer():
    agent = LeadWriter.__new__(LeadWriter)
    agent.name, agent.model = "LeadWriter", "替身"
    agent.logger = logging.getLogger(__name__)
    agent.llm_total_tokens = agent.llm_call_count = 0
    return agent


async def fragments(raw, on_delta):
    for start in range(0, len(raw), 7):
        await on_delta(raw[start:start + 7])
    return raw


def deltas(events):
    text = defaultdict(str)
    for row in events:
        if row["type"] == "content_delta":
            text[row["item_id"]] += row["payload"]["text"]
    return text


def test_真实批次与多层子项的重试编号稳定且有界(monkeypatch):
    from service.deep_research_v2 import 调用回放 as replay

    task_id = str(uuid4())
    state = {"_task_id": task_id, "_node": "research", "iteration": 0, "_attempt": 1}
    document_id = "doc_356d20fa43fe65ab141af705"
    batch_hash = "c93ef21303fa60421e85838942659482fd5eea2ff280be3e4de29e58758019d7"

    def generate(*, overrides=None, task_attempt=1, step=2, batch=batch_hash):
        events = []
        work = {**state, **(overrides or {}), "_emit_event": events.append}
        monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": step}})
        with bind_execution(TaskExecution(None, task_attempt)), replay.bind_replay(work["_task_id"], work["_node"]):
            batch_key = (document_id, batch)
            standalone = DisplayItem.root(work, "webpage_batch", batch_key)
            page = DisplayItem.root(work, "round", 0).child("webpage", "https://example.invalid/" + "长" * 500)
            current = page.child("webpage_batch", batch_key)
            items = [standalone, page]
            for attempt in range(1, 5):
                evidence = current.child("evidence", 1)
                quote = evidence.child("quote", "很长的原文编号:" * 100)
                assert current.parent_item_id == page.item_id
                assert evidence.parent_item_id == current.item_id and quote.parent_item_id == evidence.item_id
                assert current.attempt == evidence.attempt == quote.attempt == attempt
                items.extend([current, evidence, quote])
                if attempt < 4:
                    current = current.next_attempt(work, "模拟输出截断")
        return items, events

    items, events = generate()
    assert (items, events) == generate()
    ids = [item.item_id for item in items]
    assert len(set(ids)) == len(ids)
    maximum = TaskEvent.__table__.c.item_id.type.length
    assert maximum == TaskEvent.__table__.c.parent_item_id.type.length == 128
    for item in items:
        assert item.item_id.startswith(item.item_type + ":")
        assert len(item.item_id) <= maximum and len(item.parent_item_id) <= maximum
        # Writer 把显示项字段保存在产物里，恢复时由这些字段重建已发送的编号。
        restored = DisplayItem(**json.loads(json.dumps(asdict(item))))
        assert (restored.item_id, restored.parent_item_id) == (item.item_id, item.parent_item_id)
    for index, event in enumerate(events):
        assert event["item_id"] == items[2 + index * 3].item_id
        assert event["payload"]["next_item_id"] == items[5 + index * 3].item_id
        assert len(event["payload"]["next_item_id"]) <= maximum
    variants = [generate(overrides={field: value})[0][0].item_id for field, value in (
        ("_task_id", str(uuid4())), ("_node", "re_research"),
    )]
    variants.extend([generate(step=3)[0][0].item_id, generate(batch="f" * 64)[0][0].item_id])
    assert len(set([ids[0], *variants])) == 5
    replayed_items, replayed_events = generate(overrides={"_attempt": 2, "iteration": 1}, task_attempt=2)
    assert replayed_items == items
    assert all(event["payload"]["task_attempt"] == 2 for event in replayed_events)


def test_SQLite事件写入拒绝超长编号且不占用序号(monkeypatch):
    from sqlalchemy.orm import sessionmaker
    from Cookie鉴权验收应用 import create_acceptance_app, TASK_A, SESSION_A, USER_A

    engine = create_acceptance_app().state.engine
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr("core.database.SessionLocal", factory)
    lease = TaskLease(TASK_A, str(SESSION_A), "离线测试", 0, datetime.now(timezone.utc), str(USER_A))
    recorder = ResearchEventRecorder(task_id=TASK_A, session_id=str(SESSION_A), user_id=str(USER_A), lease=lease)
    state = {"_task_id": TASK_A, "_node": "research"}
    item = DisplayItem.root(state, "webpage_batch", "大" * 500).child("evidence", 1)
    try:
        for field in ("item_id", "parent_item_id", "next_item_id"):
            event = item.event("retrying", next_item_id=item.item_id)
            (event["payload"] if field == "next_item_id" else event)[field] = "字" * 129
            with pytest.raises(ResearchEventPersistenceError, match=rf"{field} 为 129 字符，超过 128"):
                recorder.record(event)
        saved = recorder.record({**item.event("item_started"), "item_id": "字" * 128})
        assert saved.seq == 1
        assert saved.item_id == "字" * 128
        assert saved.parent_item_id == item.parent_item_id
        with factory() as db:
            assert db.scalars(select(TaskEvent.seq)).all() == [1]
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_Scout按调用位置复现搜索与网页编号():
    scout = DeepScout.__new__(DeepScout)
    scout.name = "DeepScout"
    scout.logger = logging.getLogger(__name__)
    scout.web_reader = object()
    scout.tool_definitions = {"web_read": object()}
    scout.tool_runtime = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(value=[])))
    scout._ensure_tool_runtime = lambda: None
    scout._execute_search_once = AsyncMock(return_value=[])

    async def generate(position):
        events = []
        work = {"_node": "research", "_task_id": "同一任务", "allowed_domains": [], "_emit_event": events.append}
        await scout._execute_search("同一检索词", state=work, display_key=position)
        await scout._enrich_results_with_full_text(
            work, [{"url": "https://example.invalid/doc", "title": "原文"}],
            section_id="同一章节", display_key=position,
        )
        return {row["item_type"]: row["item_id"] for row in events if row["type"] == "item_started"}

    initial = await generate(("initial",))
    replacement = await generate(("replacement",))
    assert initial == await generate(("initial",))
    assert initial.keys() == replacement.keys() == {"search", "webpage"}
    assert set(initial.values()).isdisjoint(replacement.values())


@pytest.mark.asyncio
async def test_计划章节及首尾分别核对原始增量与采纳结果(monkeypatch):
    from service.deep_research_v2 import citation_verification

    events = []
    state = create_initial_state("比较公司收入", "会话", [], critic_enabled=False)
    state["_emit_event"] = events.append
    architect = ChiefArchitect("offline", "https://offline.invalid", min_sections=3, max_sections=3, complex_max_sections=3)
    outline = [{"id": ident, "title": f"标题 {i}", "description": f'第{i}节\n含引号"与中文'}
               for i, ident in enumerate(("a", "b", "c", "d"), 1)]
    outline[-1]["description"] += "待合并"
    plan = json.dumps({"outline": outline, "research_contract": {}}, ensure_ascii=True)

    async def plan_response(**kwargs):
        return await fragments(plan, kwargs["on_delta"])
    architect.call_llm = plan_response
    try:
        await architect._initial_planning(state)
    finally:
        await architect.client.close()
    plan_sections = [row for row in events if row["type"] == "content_completed" and row["item_type"] == "plan_section"]
    assert [deltas(events)[row["item_id"]] for row in plan_sections] == [row["description"] for row in outline]
    adopted_plan = next(row["payload"]["outline"] for row in events
                        if row["type"] == "content_completed" and row["item_type"] == "plan")
    assert adopted_plan == state["outline"] and len(adopted_plan) == 3

    _, source = material()
    state["raw_sources"] = [source]
    await extract_source(Model([encode([proposal(content=" 原始证据 "), proposal(content=" 同句异文 ")])]), state, source)
    fact_results = [row for row in events if row["type"] == "content_completed" and row["item_type"] == "evidence"]
    assert [deltas(events)[row["item_id"]] for row in fact_results] == [" 原始证据 ", " 同句异文 "]
    assert [row["payload"]["fact"] for row in fact_results] == [state["facts"][0], state["facts"][0]]

    agent = writer()
    body = '正文\n引号" [待清理](https://foreign.invalid/)'
    summary, conclusions, outlook = '摘要\n含中文', ["结论一", "带引号的结论二\""], "最终展望"
    synthesis = {"outlook": outlook, "conclusions": [{"text": conclusions[0]}, conclusions[1]],
                 "executive_summary": summary, "claims": []}

    async def response(**kwargs):
        result = synthesis if "主编" in kwargs["system_prompt"] else {"claims": [], "content": body}
        return await fragments(json.dumps(result, ensure_ascii=True), kwargs["on_delta"])

    async def verify(*args):
        return {"status": "not_executed"}
    monkeypatch.setattr(citation_verification, "verify_stage_citations", verify)
    agent.call_llm = response
    await agent._write_section(state, state["outline"][0])
    await agent._synthesize_report(state)
    section = next(row for row in events if row["type"] == "content_completed" and row["item_type"] == "section")
    assert deltas(events)[section["item_id"]] == body
    assert section["payload"]["content"] == state["draft_sections"]["a"]
    assert "foreign.invalid" not in section["payload"]["content"]
    parts = [row for row in events if row.get("item_type") == "synthesis" and row["type"] == "content_completed"]
    assert [deltas(events)[row["item_id"]] for row in parts] == [outlook, *conclusions, summary]
    accepted = state["report_synthesis"]
    assert [row["payload"]["content"] for row in parts] == [
        accepted["outlook"], *[agent._conclusion_text(row) for row in accepted["conclusions"]],
        accepted["executive_summary"],
    ]


@pytest.mark.asyncio
async def test_模型重试和业务重试各开新块(monkeypatch):
    from service.deep_research_v2.agents import base
    from unittest.mock import AsyncMock

    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter",
                        lambda: SimpleNamespace(count_messages=lambda messages: 30))
    state, source = material()
    await extract_source(Model([encode([proposal()])]), state, source)
    events = []
    state["_emit_event"] = events.append
    agent = writer()
    monkeypatch.setattr(base, "default_agent_max_attempts", lambda: 2)
    monkeypatch.setattr(base, "default_fallback_model", lambda: "替身")
    sleep = asyncio.sleep

    async def fast_retry(delay):
        if delay < 1:
            await sleep(delay)
    monkeypatch.setattr(base, "asyncio", SimpleNamespace(**{
        key: getattr(asyncio, key) for key in dir(asyncio) if key != "sleep"}, sleep=fast_retry))
    create = AsyncMock(side_effect=[
        SDKStream(chunk('{"content":"旧候选'), httpx.ReadError("连接中断")),
        SDKStream(chunk('{"content":"仍有截断', "length")),
        SDKStream(chunk('{"content":"已采纳","claims":[]}', "stop")),
    ])
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    await agent._write_section(state, state["outline"][0])
    starts = [row for row in events if row["type"] == "item_started" and row.get("item_type") == "section"]
    retries = [row for row in events if row["type"] == "retrying"]
    assert [row["attempt"] for row in starts] == [1, 2, 3]
    assert [deltas(events)[row["item_id"]] for row in starts] == ["旧候选", "仍有截断", "已采纳"]
    for old, retry, new in zip(starts, retries, starts[1:]):
        assert retry["item_id"] == old["item_id"]
        assert retry["payload"]["next_item_id"] == new["item_id"]
        assert events.index(old) < events.index(retry) < events.index(new)
    assert agent.llm_call_count == 3 and state["draft_sections"]["a"] == "已采纳"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [True, False])
async def test_每次章节尝试都有独立失败通知(transport):
    state, source = material()
    await extract_source(Model([encode([proposal()])]), state, source)
    events = []
    state["_emit_event"] = events.append
    agent = writer()

    async def response(**kwargs):
        await kwargs["on_delta"]('{"content":"候选')
        if transport:
            raise APIConnectionError(request=httpx.Request("POST", "https://offline.invalid"))
        return '{"content":"候选'
    agent.call_llm = response
    with pytest.raises(APIConnectionError if transport else ValueError):
        await agent._write_section(state, state["outline"][0])
    failures = [row for row in events if row.get("item_type") == "section" and row["type"] == "item_failed"]
    assert len(failures) == len({row["item_id"] for row in failures}) == (1 if transport else 2)
    assert not any(row["type"] == "content_completed" for row in events)
    assert state["draft_sections"] == {}


@pytest.mark.asyncio
async def test_返工先写正文后给章节编号且只完成采纳稿(monkeypatch):
    from service.deep_research_v2 import citation_verification
    state, source = material()
    await extract_source(Model([encode([proposal()])]), state, source)
    events = []
    state.update(_emit_event=events.append, draft_sections={"a": "甲原稿", "b": "乙原稿"},
                 final_report="旧报告", critic_feedback=[{"issue_id": "i1", "description": "明确表述", "resolved_section_ids": ["a"]}])
    agent = writer()
    tries = 0
    revised = '甲修订\n含引号"'
    short = {"executive_summary": "摘要", "conclusions": [{"text": "结论"}], "outlook": "展望", "claims": []}

    async def verify(*args):
        return {"status": "not_executed"}

    async def reply(**kwargs):
        nonlocal tries
        on_delta = kwargs["on_delta"]
        if "主编" in kwargs["system_prompt"]:
            return await fragments(json.dumps(short, ensure_ascii=False), on_delta)
        tries += 1
        text = "放弃候选" if tries == 1 else revised
        start = '{"revised_sections":[{"content":' + json.dumps(text, ensure_ascii=False)
        previous = len(events)
        await on_delta(start)
        assert not any(row.get("item_type") == "section" for row in events[previous:])
        accepted = [{"issue_id": "i1", "status": "addressed",
                     "locations": [{"section_id": "a", "revised_quote": "甲修订"}],
                     "change_description": "修订表述", "evidence_summary": "格式修改",
                     "remaining_gaps": "无", "acceptance_check": "已定位修订文字", "evidence": []}]
        tail = ',"section_id":"a","claims":[]}],"issue_responses":' + json.dumps(accepted if tries == 2 else []) + "}"
        await on_delta(tail)
        return start + tail

    monkeypatch.setattr(citation_verification, "verify_stage_citations", verify)
    agent.call_llm = reply
    await agent._revise_report(state)
    candidates = [row for row in events if row.get("item_type") == "section" and row["type"] == "item_started"]
    done = [row for row in events if row.get("item_type") == "section" and row["type"] == "content_completed"]
    assert [deltas(events)[row["item_id"]] for row in candidates] == ["放弃候选", revised]
    assert len(done) == 1 and done[0]["item_id"] == candidates[1]["item_id"]
    assert done[0]["payload"]["content"] == state["draft_sections"]["a"] == revised
    assert state["draft_sections"]["b"] == "乙原稿"
    assert [row["attempt"] for row in candidates] == [1, 2]
    accepted_revision = next(row for row in events
                             if row.get("item_type") == "revision" and row["type"] == "item_completed")
    assert done[0]["parent_item_id"] == candidates[1]["parent_item_id"] == accepted_revision["item_id"]


@pytest.mark.asyncio
async def test_限字压缩和引用修复只发状态和采纳结果(monkeypatch):
    from service.deep_research_v2 import citation_repair, citation_verification
    state, source = material()
    await extract_source(Model([encode([proposal()])]), state, source)
    events = []
    state.update(_emit_event=events.append, draft_sections={"a": "甲原稿" * 60, "b": "乙原稿" * 60},
                 active_constraints={"max_body_chars": 100})
    agent = writer()
    state["final_report"] = agent._assemble_report(state, "", [], "")
    monkeypatch.setenv("REPORT_BODY_LENGTH_HARD_CHECK_ENABLED", "true")

    async def reply(**kwargs):
        assert "on_delta" not in kwargs
        if "缩写" in kwargs["system_prompt"]:
            return json.dumps({"sections": [{"id": "a", "content": "甲", "claims": []},
                                             {"id": "b", "content": "乙", "claims": []}],
                               "executive_summary": "摘要", "conclusions": [], "outlook": "", "claims": []})
        return '{"edits":[]}'

    async def verify(*args):
        return {"status": "rejected"}

    async def repair(work, *, call, assemble):
        await call("核验后修订")
        work["citation_repair"] = {"status": "applied"}
        work["final_report"] += "\n引用修订后"
        return {"status": "passed"}

    monkeypatch.setattr(citation_verification, "verify_stage_citations", verify)
    monkeypatch.setattr(citation_repair, "repair_report_citations", repair)
    agent.call_llm = reply
    await agent._fit_report_to_budget(state, "", [], "")
    shortened = state["final_report"]
    await agent._verify_and_repair_citations(state)
    assert [(row["item_type"], row["type"]) for row in events] == [
        ("length_repair", "item_started"), ("length_repair", "content_completed"),
        ("citation_check", "item_started"), ("citation_check", "item_completed"),
        ("citation_check", "content_completed"),
    ]
    assert events[1]["payload"]["content"] == shortened
    assert events[4]["payload"]["content"] == state["final_report"]


async def pass_stage(action, state, phase):
    return await action(state)


def one_node(action, *, task_id, saver, session_id="会话", user_id="用户", name="research", phase="researching"):
    builder = StateGraph(GraphState)
    builder.add_node(name, make_node(action, phase, name, task_id=task_id, user_id=user_id,
                                     session_id=session_id, execute_stage=pass_stage))
    builder.add_edge(START, name)
    builder.add_edge(name, END)
    return builder.compile(checkpointer=saver)


@pytest.mark.asyncio
async def test_图从队列取得回执且信封字段由生产者给出():
    task_id = "内存研究"
    state, _ = material()
    recorder = ResearchEventRecorder(task_id=task_id, session_id="会话", persist=False)

    async def action(work):
        _, source = material()
        await extract_source(Model([encode([proposal(), proposal(2)])]), work, source)
        return work

    saver = InMemorySaver()
    graph = one_node(action, task_id=task_id, saver=saver)
    source = graph.astream(pack_state(state), graph_config(task_id), stream_mode="custom", durability="sync")
    async with asyncio.timeout(5):
        events = [row async for row in committed_stream(source, recorder, saver, after_seq=0)]
    fact_starts = [row for row in events if row.item_type == "evidence" and row.event_type == "item_started"]
    done = [row for row in events if row.item_type == "evidence" and row.event_type == "content_completed"]
    assert done[0].seq < fact_starts[1].seq
    assert [(row.item_id, row.parent_item_id, row.item_type, row.attempt) for row in done] == [
        (row.item_id, row.parent_item_id, "evidence", 1) for row in fact_starts]
    assert all(row.payload["task_attempt"] == 1 for row in done)
    assert all(row.payload["fact"]["source_id"] == "source_1" for row in done)
    node = next(row for row in events if row.event_type == "item_started" and row.item_type == "stage")
    batch = next(row for row in events if row.item_type == "webpage_batch" and row.event_type == "item_started")
    assert batch.parent_item_id == node.item_id
    assert all(row.parent_item_id == batch.item_id for row in fact_starts)


@pytest.mark.asyncio
async def test_取消唤醒等待回执():
    from service.deep_research_v2.checkpoint_events import ProgressSink
    token = ResearchCancellationToken("任务", "会话")
    sink = ProgressSink(None, None)
    queued = asyncio.Event()
    with cancellation_context(token):
        waiter = asyncio.create_task(sink.wait_for(lambda _: queued.set(), {"type": "content_completed"}))
        await asyncio.wait_for(queued.wait(), 1)
        token.cancel()
        with pytest.raises(ResearchCancelledError):
            await asyncio.wait_for(waiter, 1)
    assert sink.waiting == {}


def submit_research(api):
    response = api.client.post(f"/sessions/{api.sid}/tasks", headers=api.headers(), json={
        "turn_id": str(uuid4()), "task_type": "research", "input": {"query": "比较营业收入"},
    })
    assert response.status_code == 201, response.text
    return response.json()["task_id"]


def stream_rows(api, task_id, *, params=None, headers=None, first=None):
    with api.stream(task_id, params=params or {}, headers=headers or {}) as response:
        assert response.status_code == 200
        rows = []
        for event in sse(response):
            rows.append(event)
            if first is not None and len([row for row in rows if "id" in row]) >= first:
                break
    return rows


def ledger(factory, task_id):
    with factory() as db:
        return db.scalars(select(TaskEvent).where(TaskEvent.task_id == UUID(task_id)).order_by(TaskEvent.seq)).all()


def isolated_url(factory):
    return factory.kw["bind"].url.set(drivername="postgresql").render_as_string(hide_password=False)


@PG
def test_PostgreSQL跨进程强杀后整批重抽并校验真实订阅(api, monkeypatch, tmp_path):
    monkeypatch.setenv("TASK_STREAM_BATCH_SIZE", "3")
    task_id = submit_research(api)
    command = [sys.executable, str(Path(__file__).resolve())]
    env = {**os.environ, "步骤4测试数据库": isolated_url(api.factory),
           "步骤4测试目录": str(tmp_path), "LANGFUSE_ENABLED": "0", "EVAL_TRACE_ENABLED": "0"}
    with (tmp_path / "强杀进程日志.txt").open("w") as output:
        process = subprocess.Popen([*command, "中断"], env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            end = time.monotonic() + 25
            while not any(row.event_type == "content_completed" for row in ledger(api.factory, task_id)):
                assert process.poll() is None, (tmp_path / "强杀进程日志.txt").read_text()
                assert time.monotonic() < end, (tmp_path / "强杀进程日志.txt").read_text()
                time.sleep(0.04)
            before = stream_rows(api, task_id, first=3)
            process.kill()
            process.wait(10)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(10)
    with api.factory.begin() as db:
        task = db.get(Task, UUID(task_id))
        task.lease_until = datetime.now(timezone.utc) - timedelta(seconds=1)
    with api.stream(task_id, params={"after_seq": 0}, headers={"Last-Event-ID": business(before)[-1]["id"]}) as response:
        tail = sse(response)
        assert next(tail)["retry"] == "3000"
        assert any(row.get("comment") == "heartbeat" or row.get("event") == "heartbeat" for row in tail)
    subprocess.run([*command, "恢复"], env=env, check=True, timeout=45)
    resumed = stream_rows(api, task_id, headers={"Last-Event-ID": business(before)[-1]["id"]})
    via_query = stream_rows(api, task_id, params={"after_seq": business(before)[-1]["id"]})
    all_events = business(before) + business(resumed)
    assert business(via_query) == business(resumed)
    assert [int(row["id"]) for row in all_events] == list(range(1, len(all_events) + 1))
    assert all_events[-1]["event"] == "task_failed"  # 测试专用图用终态关闭订阅，完整交付由真实验收入口覆盖
    events = ledger(api.factory, task_id)
    facts = [row for row in events if row.item_type == "evidence" and row.event_type == "content_completed"]
    assert [row.payload["task_attempt"] for row in facts] == [1, 2, 2]
    original, extracted_again, second = facts
    assert original.item_id == extracted_again.item_id != second.item_id
    assert original.intent_id != extracted_again.intent_id
    for completed in (extracted_again, second):
        assert any(row.event_type == "content_delta" and row.item_id == completed.item_id
                   and row.payload["task_attempt"] == 2 and row.seq < completed.seq for row in events)
    latest_facts = {row.item_id: row for row in facts}
    baseline_id = submit_research(api)
    subprocess.run([*command, "对照"], env=env, check=True, timeout=45)
    baseline = [row for row in ledger(api.factory, baseline_id)
                if row.item_type == "evidence" and row.event_type == "content_completed"]
    keys = ("id", "content", "related_sections", "sentence_ids")
    assert [row.payload["task_attempt"] for row in latest_facts.values()] == [2, 2]
    assert [[row.payload["fact"][key] for key in keys] for row in latest_facts.values()] == [
        [row.payload["fact"][key] for key in keys] for row in baseline]
    assert original.seq < next(row.seq for row in events
                               if row.item_type == "evidence" and row.payload["task_attempt"] == 2)


async def pg_task(mode, url):
    import core.database as database
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url
    from sqlalchemy.orm import sessionmaker

    target = make_url(url)
    if os.getenv("STAGE3_POSTGRES") != "1" or not (target.database or "").startswith("阶段2验收_"):
        raise RuntimeError("强杀测试只能使用本次基线夹具生成的隔离库")
    engine = create_engine(target)
    database.SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    pool = build_pool(url)
    await pool.open()
    try:
        await pool.wait()
        claimed = worker.claim_next_task("research", f"步骤4测试-{mode}")
        assert claimed is not None
        saver = LeaseFencedPostgresSaver(pool, lease=claimed.lease)
        recorder = ResearchEventRecorder(task_id=claimed.id, session_id=claimed.session_id,
                                         user_id=claimed.user_id, lease=claimed.lease)
        execution = TaskExecution(claimed.lease, claimed.attempt,
                                  token=ResearchCancellationToken(claimed.id, claimed.session_id))

        async def action(state):
            _, source = material()
            if mode == "中断":
                class Paused(Model):
                    async def call_llm(self, system, prompt, *, on_delta, **kwargs):
                        await on_delta(encode([proposal()])[:-2] + ",")
                        await asyncio.Event().wait()
                model = Paused([])
            elif mode == "恢复":
                class Resume(Model):
                    async def call_llm(self, system, prompt, **kwargs):
                        assert "已保留的证据" not in json.loads(prompt)
                        return await super().call_llm(system, prompt, **kwargs)
                model = Resume([encode([proposal(), proposal(2)])])
            else:
                model = Model([encode([proposal(), proposal(2)])])
            await extract_source(model, state, source)
            return state

        async def run(task, _):
            graph = one_node(action, task_id=task.id, saver=saver, session_id=task.session_id, user_id=task.user_id)
            cfg = graph_config(task.id)
            cursor = (await graph.aget_state(cfg)).values
            state, _ = material()
            stream = graph.astream(None if cursor else pack_state(state), cfg,
                                   stream_mode="custom", durability="sync")
            async with aclosing(committed_stream(stream, recorder, saver, after_seq=0)) as events:
                async for _ in events:
                    pass
            assert not (await graph.aget_state(cfg)).next
            await asyncio.to_thread(finish_task, task.lease, reason="测试结束", error_code="fixture_finished")

        await worker.TaskExecutor(saver, handlers={"research": run}).run_claimed_task(claimed, execution)
        with database.SessionLocal() as db:
            row = db.get(Task, UUID(claimed.id))
            assert row.error_code == "fixture_finished", row.error_message
    finally:
        await pool.close()
        engine.dispose()


@PG
@pytest.mark.asyncio
async def test_PostgreSQL取消接口拒绝队列进度并关闭静默模型(api, monkeypatch, record_property):
    from unittest.mock import AsyncMock
    monkeypatch.setenv("RESEARCH_DELTA_FLUSH_CHARS", "1")
    task_id = await asyncio.to_thread(submit_research, api)
    pool = build_pool(isolated_url(api.factory))
    await pool.open()
    try:
        await pool.wait()
        claimed = await asyncio.to_thread(worker.claim_next_task, "research", "取消测试")
        assert claimed.id == task_id
        saver = LeaseFencedPostgresSaver(pool, lease=claimed.lease)
        recorder = ResearchEventRecorder(task_id=task_id, session_id=claimed.session_id,
                                         user_id=claimed.user_id, lease=claimed.lease)
        agent = writer()
        closed = asyncio.Event()
        marks = {}

        async def mark_close():
            marks["close"] = time.monotonic()
            closed.set()

        model = SDKStream(chunk('{"content":"已收到'), lambda: asyncio.Event().wait())
        model.close = mark_close
        agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=model))))
        initial, source = material()
        await extract_source(Model([encode([proposal()])]), initial, source)
        allow_write = asyncio.Event()

        async def action(state):
            await agent._write_section(state, state["outline"][0])
            return state

        async def run(task, _):
            graph = one_node(action, task_id=task.id, saver=saver, session_id=task.session_id,
                             user_id=task.user_id, name="write", phase="writing")
            stream = graph.astream(pack_state(initial), graph_config(task.id), stream_mode="custom", durability="sync")
            async with aclosing(committed_stream(stream, recorder, saver, after_seq=0)) as rows:
                async for row in rows:
                    if row.event_type == "content_delta":
                        allow_write.set()
                        await asyncio.Event().wait()

        async def observe_token():
            await token.wait()
            marks["token"] = time.monotonic()

        token = ResearchCancellationToken(task_id, claimed.session_id)
        execution = TaskExecution(claimed.lease, claimed.attempt, token=token)
        observing = asyncio.create_task(observe_token())
        running = asyncio.create_task(worker.TaskExecutor(saver, handlers={"research": run}).run_claimed_task(claimed, execution))
        try:
            await asyncio.wait_for(allow_write.wait(), 10)
            path = f"/sessions/{api.sid}/tasks/{task_id}/cancel"
            marks["http"] = time.monotonic()
            response = await asyncio.to_thread(api.client.post, path, headers=api.headers())
            assert response.status_code == 202
            illegal = {"type": "content_delta", "item_id": "排队写入", "parent_item_id": None,
                       "item_type": "section", "attempt": 1, "payload": {"text": "不应提交"}}
            with pytest.raises(ResearchCancelledError):
                await asyncio.to_thread(recorder.record, illegal, progress=True)
            await asyncio.wait_for(closed.wait(), 2)
            await asyncio.wait_for(observing, 2)
            await asyncio.wait_for(running, 5)
        finally:
            for task in (observing, running):
                if not task.done():
                    task.cancel()
            await asyncio.gather(observing, running, return_exceptions=True)
        from_http = (marks["close"] - marks["http"]) * 1000
        from_token = (marks["close"] - marks["token"]) * 1000
        record_property("取消请求至关闭毫秒", from_http)
        record_property("令牌唤醒至关闭毫秒", from_token)
        assert from_http < 1000
        assert abs(from_token) < 1000
        events = await asyncio.to_thread(ledger, api.factory, task_id)
        assert len([row for row in events if row.event_type == "content_delta"]) == 1
        assert not any(row.event_type == "content_completed" for row in events)
        assert events[-1].payload["error_code"] == "cancelled"
        response = await asyncio.to_thread(api.client.get, f"/sessions/{api.sid}/tasks/{task_id}",
                                           headers=api.headers())
        assert response.status_code == 200 and response.json()["status"] == "cancelled"
    finally:
        await pool.close()


@PG
@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [False, True])
async def test_PostgreSQL章节进度先于阶段提交和失败终态(api, invalid):
    task_id = await asyncio.to_thread(submit_research, api)
    pool = build_pool(isolated_url(api.factory))
    await pool.open()
    try:
        await pool.wait()
        claimed = await asyncio.to_thread(worker.claim_next_task, "research", "章节事务测试")
        assert claimed.id == task_id
        saver = LeaseFencedPostgresSaver(pool, lease=claimed.lease)
        recorder = ResearchEventRecorder(task_id=task_id, session_id=claimed.session_id,
                                         user_id=claimed.user_id, lease=claimed.lease)
        agent = writer()
        calls = 0

        async def response(**kwargs):
            nonlocal calls
            calls += 1
            raw = '{"content":"候选' if invalid else '{"content":"采纳正文","claims":[]}'
            return await fragments(raw, kwargs["on_delta"])

        agent.call_llm = response
        initial, source = material()
        await extract_source(Model([encode([proposal()])]), initial, source)

        async def action(state):
            await agent._write_section(state, state["outline"][0])
            state["final_report"] = state["draft_sections"]["a"]
            return state

        graph = one_node(action, task_id=task_id, saver=saver, session_id=claimed.session_id,
                         user_id=claimed.user_id, name="write", phase="writing")

        async def run(task, _):
            # 让其他进度写入者和章节进度事件争用同一任务行。
            extra = [asyncio.create_task(asyncio.to_thread(recorder.record, {
                "type": "item_completed", "item_id": f"并发事件:{n}", "parent_item_id": None,
                "item_type": "stage", "attempt": 1, "payload": {},
            }, progress=True)) for n in range(4)]
            stream = graph.astream(pack_state(initial), graph_config(task.id), stream_mode="custom", durability="sync")
            try:
                async with aclosing(committed_stream(stream, recorder, saver, after_seq=0)) as rows:
                    async for _ in rows:
                        pass
            finally:
                await asyncio.gather(*extra)
            await asyncio.to_thread(finish_task, task.lease, reason="测试结束", error_code="fixture_finished")

        token = ResearchCancellationToken(task_id, claimed.session_id)
        execution = TaskExecution(claimed.lease, claimed.attempt, token=token)
        runner = worker.TaskExecutor(saver, handlers={"research": run})
        await asyncio.wait_for(runner.run_claimed_task(claimed, execution), 20)
        events = await asyncio.to_thread(ledger, api.factory, task_id)
        results = [row for row in events if row.item_type == "section" and row.event_type == "content_completed"]
        assert [row.seq for row in events] == list(range(1, len(events) + 1))
        assert len([row for row in events if (row.item_id or "").startswith("并发事件:")]) == 4
        if invalid:
            assert calls == 2 and not results
            assert len([row for row in events if row.item_type == "section" and row.event_type == "item_failed"]) == 2
            assert events[-1].payload["error_code"] == "task_execution_failed"
        else:
            assert calls == 1 and len(results) == 1
            result = results[0]
            saved = next(row for row in events if row.event_type == "item_completed" and row.item_type == "section")
            assert result.payload["content"] == saved.payload["content"] == "采纳正文"
            completed = next(row for row in events if row.item_type == "stage"
                             and row.event_type == "item_completed" and row.payload.get("node") == "write")
            assert result.item_id == saved.item_id and result.seq < saved.seq < completed.seq
            assert "persistence" not in result.payload and "persistence" not in saved.payload
            snapshot = await graph.aget_state(graph_config(task_id))
            assert snapshot.values["research"]["draft_sections"]["a"] == "采纳正文"
            assert max(row.seq for row in events if row.event_type == "content_delta") < result.seq
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(pg_task(sys.argv[1], os.environ["步骤4测试数据库"]))
