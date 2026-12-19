"""用可暂停的模型替身验证原句门禁、逐条提交和批次重放。"""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from service.deep_research_v2 import outline_evidence as evidence
from service.web_document import index_document, sentence_records


def material(text="甲公司收入十亿元。\n乙公司收入八亿元。\n丙公司收入六亿元。\n丁公司收入四亿元。"):
    url = "https://example.com/annual"
    source = {"url": url, "title": "年度报告", "id": "source_1", "content": text,
              **index_document(text, url)}
    state = {"query": "比较收入", "outline": [{"id": "a", "title": "甲"}, {"id": "b", "title": "乙"}],
             "facts": [], "raw_sources": [source], "allowed_domains": ["example.com"], "charts": [],
             "errors": [], "draft_sections": {}, "research_contract": {"explicit_requirements": [{"id": "r1"}]}}
    return state, source


def proposal(n=1, **patch):
    return {"content": f"证据 {n}", "sentence_ids": [f"s{n:06}"],
            "related_sections": ["a"], **patch}


def encode(facts):
    return json.dumps({"facts": facts}, ensure_ascii=False)


class Model:
    name = "DeepScout"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []
        self.last_finish_reason = None

    def _output_limit(self):
        return 500


    async def call_llm(self, system, prompt, *, on_delta, on_retry, **kwargs):
        self.prompts.append(json.loads(prompt))
        response = next(self.responses)
        if isinstance(response, tuple):
            self.last_finish_reason, chunks = response
        else:
            self.last_finish_reason, chunks = "stop", [response]
        for chunk in chunks:
            await on_delta(chunk)
        return "".join(chunks)


@pytest.fixture(autouse=True)
def offline_counter(monkeypatch):
    from service import qwen_token_counter
    monkeypatch.setattr(qwen_token_counter, "get_qwen_token_counter",
                        lambda: type("Counter", (), {"count_messages": lambda self, messages:
                                                    sum(len(row["content"]) for row in messages)})())


@pytest.mark.parametrize("patch, reason", [
    ({"sentence_ids": []}, "sentence_not_found"),
    ({"sentence_ids": ["s900001"]}, "sentence_not_found"),
    ({"related_sections": []}, "invalid_section"),
    ({"related_sections": ["unknown"]}, "invalid_section"),
    ({"requirement_ids": ["r2"]}, "invalid_requirement"),
    ({"sentence_ids": "s000001"}, "invalid_format"),
    ({"content": " \n", "related_sections": []}, "invalid_format"),
    ({"requirement_ids": [0]}, "invalid_format"),
])
def test_单条校验(patch, reason):
    state, source = material()
    assert evidence.validate_proposal(state, source, proposal(**patch), sentence_records(source)) == (None, reason)


@pytest.mark.asyncio
async def test_证据批次的旧缓存键随尝试变化且显示编号稳定(monkeypatch):
    from service.deep_research_v2 import 调用回放 as replay

    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 2}})

    async def run(attempt):
        state, source = material()
        events = []
        state.update(_node="research", _attempt=attempt, _emit_event=events.append)
        with replay.bind_replay("研究任务", "research"):
            await evidence.extract_source(Model([encode([proposal()])]), state, source)
        done = next(row for row in events if row["type"] == "content_completed")
        return done["parent_item_id"], done["item_id"], done["payload"]["root_hash"]

    original, restarted = await run(1), await run(2)
    assert original[:2] == restarted[:2]
    assert original[2] != restarted[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("same_chunk", [False, True])
async def test_等待首条结果回执才处理下一条(monkeypatch, invalid, same_chunk):
    from service.deep_research_v2 import 研究流式输出 as display
    state, source = material()
    recorded = []
    state["_emit_event"] = recorded.append
    waiting, release = asyncio.Event(), asyncio.Event()

    async def submit(work, raw):
        waiting.set()
        await release.wait()
        recorded.append(raw)
    monkeypatch.setattr(display, "emit_with_receipt", submit)
    first = proposal(related_sections=["不存在"]) if invalid else proposal(content=" 中文\n引号\" ")
    first_part = '{"facts":[' + json.dumps(first, ensure_ascii=False) + ","
    second_part = json.dumps(proposal(2), ensure_ascii=False) + "]}"
    chunks = [first_part + second_part] if same_chunk else [first_part, second_part]
    task = asyncio.create_task(evidence.extract_source(Model([("stop", chunks)]), state, source))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert [event["type"] for event in recorded if event.get("item_type") == "evidence"] == (
            ["item_started", "content_delta"])
        assert not state["facts"]
        release.set()
        await asyncio.wait_for(task, 2)
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    starts = [row for row in recorded if row["type"] == "item_started" and row["item_type"] == "evidence"]
    result = next(row for row in recorded if row["type"] == ("evidence_rejected" if invalid else "content_completed"))
    assert recorded.index(result) < recorded.index(starts[1])
    if invalid:
        assert result["payload"]["reason_text"] == "关联章节无效"


@pytest.mark.asyncio
async def test_六种拒绝事件不会进入实际写作输入(monkeypatch):
    from service.deep_research_v2.agents.writer import LeadWriter
    from service.deep_research_v2.quality_pipeline import bind_verified_evidence
    import logging

    state, source = material()
    events = []
    state["_emit_event"] = events.append
    accepted = proposal(content="保留摘要")
    rejected = [
        proposal(content="未知原句", sentence_ids=["s800000"]),
        proposal(content="未知章节", related_sections=["c"]),
        proposal(content="未知要求", requirement_ids=["r2"]),
        proposal(content="错误格式", related_sections="a"),
    ]
    cut = encode([accepted, *rejected])[:-2] + ',{"content":"未写完的条目'
    await evidence.extract_source(Model([("length", [cut]), encode([])]), state, source)
    forbidden, external = material()
    forbidden["allowed_domains"] = ["different.example"]
    forbidden["_emit_event"] = events.append
    await evidence.extract_source(Model([encode([proposal(content="域外证据")]), encode([])]), forbidden, external)
    failures = [row["payload"] for row in events if row["type"] == "evidence_rejected"]
    assert {row["reason_code"]: row["reason_text"] for row in failures} == evidence.REJECTION_TEXT
    assert [row["content"] for row in state["facts"]] == ["保留摘要"]
    assert not forbidden["facts"]
    assert bind_verified_evidence(state)["facts_kept"] == 1

    from test_流式步骤4模型调用 import SDKStream, chunk
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    writer = LeadWriter.__new__(LeadWriter)
    writer.logger, writer.name, writer.model = logging.getLogger(__name__), "LeadWriter", "替身"
    writer.llm_call_count = writer.llm_total_tokens = 0

    async def reply(**kwargs):
        assert kwargs["stream"] is True
        prompt = next(row["content"] for row in kwargs["messages"] if row["role"] == "user")
        assert "甲公司收入十亿元" in prompt
        assert state["facts"][0]["id"] in prompt
        assert all(row["content"] not in prompt for row in rejected)
        assert "未写完的条目" not in prompt and "域外证据" not in prompt
        return SDKStream(chunk('{"content":"章节正文","claims":[]}', "stop"))
    writer.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=reply))))
    await writer._write_section(state, state["outline"][0])
    assert state["draft_sections"]["a"] == "章节正文"


@pytest.mark.asyncio
async def test_句组去重只合并章节以及表格选择不同不去重():
    state, source = material("单位说明。\n|公司|收入|\n|甲|10|\n|乙|8|\n口径说明。")
    raw = sentence_records(source)
    table_ids = [row["id"] for row in raw if "|" in row["text"]]
    events = []
    state["_emit_event"] = events.append
    facts = [
        proposal(sentence_ids=table_ids[:2], content="第一份文字", requirement_ids=["r1"]),
        proposal(sentence_ids=table_ids[:2][::-1], content="另一份文字", related_sections=["b"]),
        proposal(sentence_ids=table_ids[1:2], content="独立选句"),
    ]
    await evidence.extract_source(Model([encode(facts)]), state, source)
    first, distinct = state["facts"]
    results = [row["payload"] for row in events if row["type"] == "content_completed"]
    assert [row["duplicate"] for row in results] == [False, True, False]
    assert results[1]["evidence_id"] == first["id"] == evidence.fact_id(source["document_id"], table_ids[:2])
    assert results[1]["content"] == first["content"] == "第一份文字"
    assert first["requirement_ids"] == ["r1"] and first["related_sections"] == ["a", "b"]
    assert first["supporting_quotes"] == distinct["supporting_quotes"] and first["id"] != distinct["id"]
    _, different = material("另外一个网页的正文。\n" + source["content"])
    assert evidence.fact_id(different["document_id"], table_ids[:2]) != first["id"]


@pytest.mark.asyncio
async def test_截断恢复提示与拆分预算():
    state, source = material()
    events = []
    state["_emit_event"] = events.append
    cut = encode([proposal()])[:-2] + ',{"content":"未写完'
    model = Model([("length", [cut]), "{", encode([proposal(2)]), encode([proposal(3)])])
    await evidence.extract_source(model, state, source)
    assert all(p["已保留的证据"][0]["content"] == "证据 1" for p in model.prompts[1:])
    assert [row["id"] for p in model.prompts[2:] for row in p["sentences"]] == ["s000002", "s000003", "s000004"]
    assert [row["selected_sentence_ids"] for row in state["facts"]] == [["s000001"], ["s000002"], ["s000003"]]
    assert any(row["payload"].get("split_paths") == ["0", "1"] for row in events if row["type"] == "retrying")
    assert all(row["input_tokens"] <= row["input_budget"] for row in state["evidence_extraction_metrics"])


@pytest.mark.asyncio
async def test_恢复拒绝篡改的原文并优先完整缓存(monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import StateGraph, START, END

    state, source = material()
    events = []
    state["_emit_event"] = events.append
    await evidence.extract_source(Model([encode([proposal(), proposal(2)])]), state, source)
    first, tampered = [deepcopy(row["payload"]) for row in events if row["type"] == "content_completed"]
    quote = tampered["fact"]["supporting_quotes"][0]
    quote["text"] = "伪" * len(quote["text"])
    tampered["fact"]["quote_sha256"] = evidence.digest(tampered["fact"]["supporting_quotes"])
    reads = Mock(return_value=[first, tampered])

    async def read(*args):
        return reads(*args)
    monkeypatch.setattr(evidence, "read_batch_evidence", read)
    model = Model([encode([proposal(2)])])
    crash = True

    async def node(_):
        fresh, doc = material()
        await evidence.extract_source(model, fresh, doc)
        if crash:
            raise RuntimeError("批次已经缓存，节点中断")
        return {"facts": fresh["facts"]}

    builder = StateGraph(dict)
    builder.add_node("extract", node)
    builder.add_edge(START, "extract")
    builder.add_edge("extract", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "证据回读"}}
    with pytest.raises(RuntimeError, match="节点中断"):
        await graph.ainvoke({}, config)
    crash = False
    result = await graph.ainvoke(None, config)
    reads.assert_called_once()
    assert model.prompts[0]["已保留的证据"] == [{"sentence_ids": ["s000001"], "content": "证据 1"}]
    assert result["facts"][1]["supporting_quotes"][0]["text"] == "乙公司收入八亿元。"
    assert [fact["id"] for fact in result["facts"]] == [first["evidence_id"], tampered["evidence_id"]]


@pytest.mark.asyncio
async def test_整批断尾同块已闭合证据保留且重试只合并章节():
    state, source = material()
    events = []
    state["_emit_event"] = events.append
    initial = encode([proposal(content="首份证据", requirement_ids=["r1"])])[:-1] + "!"
    repeated = proposal(content="重试异文", related_sections=["b"])
    model = Model([initial, encode([repeated, proposal(2)])])
    await evidence.extract_source(model, state, source)
    assert model.prompts[1]["已保留的证据"] == [{"content": "首份证据", "sentence_ids": ["s000001"]}]
    first = state["facts"][0]
    assert first["content"] == "首份证据" and first["requirement_ids"] == ["r1"]
    assert first["related_sections"] == ["a", "b"]
    results = [row for row in events if row["type"] == "content_completed"]
    assert results[0]["payload"]["evidence_id"] == results[1]["payload"]["evidence_id"]
    assert results[1]["payload"]["duplicate"] and results[0]["item_id"] != results[1]["item_id"]
