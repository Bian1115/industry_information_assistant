"""用生产图和固定模型片段检查显式事件；保存器用内存模拟提交边界。"""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from service.deep_research_v2.agents.architect import ChiefArchitect
from service.deep_research_v2.agents.critic import CriticMaster
from service.deep_research_v2.agents.scout import DeepScout
from service.deep_research_v2.agents.wizard import CodeWizard
from service.deep_research_v2.agents.writer import LeadWriter
from service.deep_research_v2.checkpoint_events import committed_stream, requires_commit
from service.deep_research_v2.delivery import build_complete_event, checkpoint_id_of
from service.deep_research_v2.graph import build_graph, graph_config, pack_state
from service.deep_research_v2.outline_evidence import EvidenceBatch, REJECTION_TEXT, extract_source
from service.deep_research_v2.state import create_initial_state
from service.deep_research_v2.研究流式输出 import DisplayItem
from service.research_events import (
    ResearchEventPersistenceError, ResearchEventRecorder, make_research_event, task_event,
)
from service.web_document import index_document
from service.code_sandbox import DisabledSandboxProvider

OLD_EVENTS = set("""phase node_completed section_content report_draft review warning phase_skipped
outline_revision research_start research_resumed research_step thought action observation outline
search_results search_progress research_progress search_budget source_scope source_recovery
revision_complete code code_result code_fix chart charts""".split())


class CapturedEvents(ResearchEventRecorder):
    def __init__(self, task_id):
        super().__init__(task_id=task_id, session_id="替身会话", persist=False)
        self.rows = []

    def record(self, event, intent_id=None, **kwargs):
        row = super().record(event, intent_id, **kwargs)
        self.rows.append(row.to_wire())
        return row


class CapturingSaver(InMemorySaver):
    """内存保存成功后记录完成意图，供浏览器替身使用。"""

    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder
        self.intents = set()

    def capture(self, intents, kind):
        for intent in intents:
            if intent["intent_id"] in self.intents:
                continue
            self.intents.add(intent["intent_id"])
            event = intent["event"]
            assert requires_commit(event)
            self.recorder.record({**event, "payload": {**event["payload"], "persistence": {"kind": kind}}},
                                 intent["intent_id"])

    async def aput(self, config, checkpoint, metadata, new_versions):
        result = await super().aput(config, checkpoint, metadata, new_versions)
        self.capture(checkpoint["channel_values"].get("checkpoint_events", []), "checkpoint")
        return result

    async def aput_writes(self, config, writes, task_id, task_path=""):
        for channel, artifact in writes:
            if channel == "__return__" and isinstance(artifact, dict) and "section_id" in artifact and "content" in artifact:
                completed = [row["event_type"] for row in self.recorder.rows
                             if row["item_type"] == "section"
                             and row["payload"].get("section_id") == artifact["section_id"]
                             and row["event_type"] in {"content_completed", "item_completed"}]
                assert completed == ["content_completed", "item_completed"]
        await super().aput_writes(config, writes, task_id, task_path)
        for channel, artifact in writes:
            if channel == "__return__" and isinstance(artifact, dict):
                self.capture(artifact.get("checkpoint_events", []), "task_result")


async def respond(value, callback):
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True)
    for pos in range(0, len(raw), 13):
        await callback(raw[pos:pos + 13])
    return raw


@pytest.mark.parametrize("field", ["item_id", "parent_item_id", "item_type"])
def test_显式字段缺失严格报错或保留载荷回退(field, caplog):
    args = {"task_id": "替身", "seq": 7, "intent_id": "意图"}
    raw = task_event("替身", 2, "item_started", query="研究问题")
    assert make_research_event(raw, **args).parent_item_id is None
    del raw[field]
    with pytest.raises(ResearchEventPersistenceError, match=field):
        make_research_event(raw, **args)
    fallback = make_research_event(raw, **args, strict=False)
    assert (fallback.item_id, fallback.item_type, fallback.parent_item_id) == ("task:替身", "task", None)
    assert fallback.payload == {"query": "研究问题", "task_attempt": 2}
    assert fallback.seq == 7 and field in caplog.text


@pytest.mark.asyncio
async def test_首跑写作与编辑的显式事件及替身样例(monkeypatch):
    monkeypatch.setattr("service.qwen_token_counter.get_qwen_token_counter",
                        lambda: SimpleNamespace(count_messages=lambda messages: 300))
    url = "https://example.com/report"
    body = "甲公司2025年营业收入十亿元。\n乙公司去年营收八亿元。"
    outline = [{"id": f"sec_{i}", "title": f"章节 {i}", "description": f"研究项目 {i}", "search_queries": [f"检索 {i}"]}
               for i in range(1, 4)]
    architect = ChiefArchitect("fixture", "https://offline.invalid", min_sections=3, max_sections=3)
    scout = DeepScout("fixture", "https://offline.invalid", "fixture")
    writer = LeadWriter("fixture", "https://offline.invalid")
    critic = CriticMaster("fixture", "https://offline.invalid")
    attempts = 0

    async def plan(**kwargs):
        return await respond({"outline": outline, "research_contract": {}}, kwargs["on_delta"])

    async def write(**kwargs):
        nonlocal attempts
        if "主编" in kwargs["system_prompt"]:
            value = {"executive_summary": "甲公司收入十亿元", "conclusions": [{"text": "以年度报告为准"}],
                     "outlook": "后续跟踪下一年度", "claims": []}
        elif "编辑" in kwargs["system_prompt"]:
            value = {
                "revised_sections": [{"section_id": "sec_2", "content": f"编辑后正文。[年度报告]({url})", "claims": []}],
                "issue_responses": [{"issue_id": "user_edit", "status": "addressed",
                    "locations": [{"section_id": "sec_2", "revised_quote": "编辑后正文"}],
                    "change_description": "调整第二章", "evidence": [], "evidence_summary": "沿用原文",
                    "remaining_gaps": "无", "acceptance_check": "第二章正文已更新"}],
            }
        else:
            attempts += 1
            value = ('{"content":"第一次没有闭合' if attempts == 1
                     else {"content": f"新正文。[年度报告]({url})[清除外链](https://unknown.invalid/a)", "claims": []})
        return await respond(value, kwargs["on_delta"])

    async def evidence(system, prompt, **kwargs):
        row = {"content": "报告中的营收数字", "sentence_ids": ["s000001"],
               "related_sections": [section["id"] for section in outline]}
        return await respond({"facts": [row, row, {**row, "sentence_ids": ["s999999"]}]}, kwargs["on_delta"])

    # 使用真实搜集阶段和证据校验，替换浏览网页与发起检索的边界。
    async def research_section(state, section):
        await scout._execute_search(section["title"], state=state)
        if state["raw_sources"]:
            return
        page = scout._round_item(state).child("webpage", url)
        page.emit(state, "item_started", url=url, title="年度报告")
        source = {"id": "source_fixture", "url": url, "title": "年度报告", "content": body,
                  "read_status": "success", **index_document(body, url)}
        state["raw_sources"].append(source)
        state.setdefault("web_reader_attempts", []).append({"document_id": source["document_id"]})
        page.emit(state, "item_completed", document_id=source["document_id"], title="年度报告", url=url)
        await extract_source(scout, state, source, page_item=page)

    async def unchanged(state):
        return state

    async def stage(action, state, phase):
        return await action(state)

    architect.call_llm, writer.call_llm, scout.call_llm = plan, write, evidence
    scout._research_section = research_section
    scout._execute_search_once = AsyncMock(return_value=[])
    critic._review_content = AsyncMock(side_effect=lambda _: {
        "issues": [], "strength_points": [], "overall_assessment": {
            "dimension_scores": {"readability": 80, "comprehensiveness": 75, "depth": 85},
            "summary": "替身审核"},
    })
    fixture = {}

    async def run(state, task_id):
        recorder = CapturedEvents(task_id)
        saver = CapturingSaver(recorder)
        graph = build_graph({"architect": architect, "scout": scout, "writer": writer,
                             "data_analyst": SimpleNamespace(process=unchanged), "critic": critic},
                            saver, task_id=task_id, user_id="替身用户", session_id="替身会话", execute_stage=stage)
        config = graph_config(task_id)
        recorder.record(task_event(task_id, 1, "item_started", query=state["query"], resumed=False))
        stream = graph.astream(pack_state(state), config, stream_mode="custom", durability="sync")
        async for _ in committed_stream(stream, recorder, saver, after_seq=1):
            pass
        snapshot = await graph.aget_state(config)
        saved = snapshot.values["research"]
        recorder.record(build_complete_event(saved, task_id=task_id, checkpoint_id=checkpoint_id_of(snapshot), attempt=1))
        fixture[task_id] = recorder.rows
        return saved, recorder.rows

    try:
        state = create_initial_state("比较公司营业收入", "替身会话", [], critic_enabled=True)
        saved, rows = await run(state, "替身完整研究")
        assert len(OLD_EVENTS) == 27 and not OLD_EVENTS.intersection(e["event_type"] for e in rows)
        assert [row["seq"] for row in rows] == list(range(1, len(rows) + 1))
        by_type = Counter((e["event_type"], e["item_type"]) for e in rows)
        assert by_type["item_completed", "review"] == 1
        assert by_type["evidence_rejected", "evidence"] == 1
        assert any(e["payload"].get("duplicate") for e in rows)
        assert by_type["item_failed", "section"] == by_type["retrying", "section"] == 1
        opening = next(e for e in rows if e["item_type"] == "stage" and e["payload"].get("node") == "write"
                       and e["event_type"] == "item_started")
        headings = opening["payload"]["sections"]
        for event in rows:
            assert event["attempt"] >= 1 and len(event["item_id"]) <= 128
            assert event["payload"]["task_attempt"] == 1
            if event["item_type"] == "task":
                assert event["parent_item_id"] is None and event["item_id"] == "task:替身完整研究"
            else:
                assert event["parent_item_id"] and len(event["parent_item_id"]) <= 128
            if event["item_type"] == "section" and event["event_type"] == "item_started":
                assert event["parent_item_id"] == opening["item_id"]
                assert {key: event["payload"][key] for key in ("index", "section_id", "title")} in headings
        for heading in headings:
            stored = [e for e in rows if e["item_type"] == "section"
                      and e["payload"].get("section_id") == heading["section_id"]
                      and e["event_type"] in {"content_completed", "item_completed"}]
            assert [e["event_type"] for e in stored] == ["content_completed", "item_completed"]
            assert len({e["item_id"] for e in stored}) == 1
            assert all("persistence" not in e["payload"] for e in stored)
            raw = "".join(e["payload"]["text"] for e in rows if e["item_id"] == stored[0]["item_id"]
                          and e["event_type"] == "content_delta")
            assert raw != stored[1]["payload"]["content"]
        assert any(e["payload"].get("persistence", {}).get("kind") == "checkpoint" and e["item_type"] == "report" for e in rows)
        assert rows[-1]["payload"]["final_report"] == saved["final_report"]

        edit = {**saved, "query": "将第二章改写", "original_query": "将第二章改写",
                "execution_plan": "edit", "writing_mode": "user_edit", "critic_enabled": True}
        _, edited = await run(edit, "替身用户编辑")
        opening = next(e for e in edited if e["event_type"] == "item_started" and e["payload"].get("node") == "edit")
        revised = next(e for e in edited if e["event_type"] == "item_completed" and e["item_type"] == "section")
        assert "persistence" not in revised["payload"]
        assert revised["payload"]["section_id"] == "sec_2" and revised["payload"]["index"] == 2
        assert opening["payload"]["sections"][1]["section_id"] == "sec_2"
    finally:
        for agent in (architect, scout, writer, critic):
            await agent.client.close()

    # 这些罕见支路使用同一显示对象/入账入口定向构造，便于页面重复验收。
    edge = CapturedEvents("替身接管取消")
    progress = {"_task_id": edge.task_id, "_emit_event": edge.record}
    edge.record(task_event(edge.task_id, 1, "item_started"))
    stage_item = DisplayItem.stage(progress, edge.task_id, "research")
    stage_item.emit(progress, "item_started", node="research", title="搜集")
    round_item = stage_item.child("round", 1)
    page = round_item.child("webpage", "原文")
    batch = page.child("webpage_batch", 1)
    round_item.emit(progress, "item_started", round=1)
    page.emit(progress, "item_started", title="测试网页", url=url)
    batch.emit(progress, "item_started")
    validate = object.__new__(EvidenceBatch)
    validate.state = progress
    for index, code in enumerate(REJECTION_TEXT, 1):
        item = batch.child("evidence", index)
        item.emit(progress, "item_started", index=index)
        item.emit(progress, "content_delta", text="证据候选片段")
        await validate.reject(item, code, {"rejected": []})
    batch.emit(progress, "retrying", attempt=2, split_paths=["0", "1"], retained_count=1)
    batch.child("evidence", 9).emit(progress, "item_started", index=9)
    edge.record(task_event(edge.task_id, 2, "retrying", from_attempt=1, to_attempt=2))
    edge.record(task_event(edge.task_id, 2, "item_started", resumed=True))
    edge.record(task_event(edge.task_id, 2, "task_failed", reason="已取消", error_code="cancelled"))
    fixture[edge.task_id] = edge.rows

    failed = CapturedEvents("替身任务失败")
    failed.record(task_event(failed.task_id, 1, "item_started"))
    failed.record(task_event(failed.task_id, 1, "task_failed", reason="替身失败", error_code="task_execution_failed"))
    fixture[failed.task_id] = failed.rows
    if path := os.getenv("STEP5_FIXTURE_PATH"):
        Path(path).write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n")


@pytest.mark.asyncio
async def test_独立架构师修订与图表跳过():
    state = create_initial_state("对比营收", "替身会话", [])
    events = []
    state["_emit_event"] = events.append
    state["facts"] = [{"content": "新增事实"}]
    architect = ChiefArchitect("fixture", "https://offline.invalid")
    architect.call_llm = AsyncMock(return_value=json.dumps({
        "needs_revision": True, "revised_outline": [{"id": "sec_1", "title": "新标题"}], "revision_reason": "补证",
    }))
    try:
        await architect._check_revision(state)
    finally:
        await architect.client.close()
    assert [(event["type"], event["item_type"]) for event in events] == [
        ("item_started", "plan"), ("content_completed", "plan"),
    ]
    assert events[-1]["payload"]["outline"] == state["outline"]
    assert events[-1]["payload"]["revision"] is True
    wizard = CodeWizard("fixture", "https://offline.invalid", sandbox_provider=DisabledSandboxProvider())
    try:
        await wizard.process(state)
    finally:
        await wizard.client.close()
    assert events[-1]["item_type"] == "notice" and "跳过图表" in events[-1]["payload"]["message"]

@pytest.mark.asyncio
async def test_审核模型重试后子对象与节点完成使用同一阶段编号():
    from service.deep_research_v2.graph import make_node
    from service.deep_research_v2.研究流式输出 import stage_model_retry

    async def review(work):
        await stage_model_retry.get()(2, RuntimeError("替身传输异常"))
        work["iteration"] += 1
        DisplayItem.root(work, "review", "审核结果").emit(work, "item_completed", verdict="pass")
        return work

    async def execute(action, work, _phase):
        return await action(work)

    from langgraph.graph import START, END, StateGraph
    from service.deep_research_v2.graph import GraphState
    recorder = CapturedEvents("阶段配对")
    saver = CapturingSaver(recorder)
    builder = StateGraph(GraphState)
    builder.add_node("review", make_node(review, "reviewing", "review", task_id=recorder.task_id,
                                       user_id="测试用户", session_id="替身会话", execute_stage=execute))
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    graph = builder.compile(checkpointer=saver)
    stream = graph.astream(pack_state({"iteration": 1}), graph_config(recorder.task_id),
                           stream_mode="custom", durability="sync")
    async for _ in committed_stream(stream, recorder, saver, after_seq=0):
        pass
    first, retry, second, result, finished = recorder.rows
    assert first["item_id"] != second["item_id"]
    assert retry["payload"]["next_item_id"] == result["parent_item_id"] == finished["item_id"] == second["item_id"]
    assert finished["payload"]["iteration"] == 1
    assert finished["payload"]["attempt"] == 1 and finished["attempt"] == 2
    assert result["seq"] < finished["seq"]


@pytest.mark.asyncio
async def test_补搜新增章节后修订阶段使用新大纲():
    from langgraph.graph import START, END, StateGraph
    from service.deep_research_v2.graph import GraphState, make_node
    from service.deep_research_v2.研究流式输出 import section_metadata

    async def supplement(work):
        work["outline"].insert(1, {"id": "sec_new", "title": "补证后新增章节"})
        return work

    async def revise(work):
        new = section_metadata(work)["sec_new"]
        DisplayItem.root(work, "section", "sec_new").emit(work, "item_started", **new)
        work["final_report"] = "修订报告"
        return work

    async def execute(action, work, _phase):
        return await action(work)

    recorder = CapturedEvents("新增章节配对")
    saver = CapturingSaver(recorder)
    builder = StateGraph(GraphState)
    for name, phase, action in [("re_research", "re_researching", supplement), ("revise", "revising", revise)]:
        builder.add_node(name, make_node(action, phase, name, task_id=recorder.task_id, user_id="测试用户",
                                       session_id="替身会话", execute_stage=execute))
    builder.add_edge(START, "re_research")
    builder.add_edge("re_research", "revise")
    builder.add_edge("revise", END)
    graph = builder.compile(checkpointer=saver)
    work = {"outline": [{"id": "sec_1", "title": "原第一章"}, {"id": "sec_2", "title": "原第二章"}]}
    stream = graph.astream(pack_state(work), graph_config(recorder.task_id), stream_mode="custom", durability="sync")
    async for _ in committed_stream(stream, recorder, saver, after_seq=0):
        pass
    stage = next(row for row in recorder.rows if row["event_type"] == "item_started" and row["payload"].get("node") == "revise")
    chapter = next(row for row in recorder.rows if row["item_type"] == "section")
    assert [heading["section_id"] for heading in stage["payload"]["sections"]] == ["sec_1", "sec_new", "sec_2"]
    assert chapter["parent_item_id"] == stage["item_id"]
    assert chapter["payload"]["section_id"] == "sec_new" and chapter["payload"]["index"] == 2
