"""自主跨章修订、原稿原子替换、首尾转交和GPT请求的离线回归。"""
import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/"app"), str(Path(__file__).parent)]
from test_Writer论断引用结构 import make_state, make_writer, claim, URL
from service.deep_research_v2.writer_revision import apply_revision, record_synthesis_responses
from service.deep_research_v2.writer_input import build_revision_input, revision_evidence_ids
from service.deep_research_v2.outline_evidence import validated_facts
import test_Writer显式上下文
from test_智能体独立历史 import CharCounter
from test_流式步骤4模型调用 import sdk_stream


def fixture():
    state = make_state()
    state["draft_sections"] = {"sec_1": "旧第一章", "sec_2": "旧第二章"}
    state["facts"][0]["related_sections"] = ["sec_1"]
    state["critic_feedback"] = [{"issue_id": "I1", "resolved_section_ids": ["sec_1"], "modification": "统一口径"}]
    content = claim()["report_quote"]
    response = {"issue_id": "I1", "status": "addressed", "locations": [{"section_id":"sec_2", "revised_quote":content}],
                "change_description":"统一口径", "evidence":[{"evidence_ids":["fact_001"]}],
                "evidence_summary":"年度报告原句", "remaining_gaps":"无", "acceptance_check":"已统一"}
    result = {"revised_sections":[{"section_id":"sec_2", "content":content, "claims":[claim()]}], "issue_responses":[response]}
    return state, result, {"facts":validated_facts(state)}


class RevisionTests(unittest.IsolatedAsyncioTestCase):
    def test_cross_chapter_selection_and_original_unchanged(self):
        state, result, packet = fixture(); original=copy.deepcopy(state)
        proposal, changed = apply_revision(state,result,state["critic_feedback"],packet)
        self.assertEqual(changed,["sec_2"])
        self.assertEqual(proposal["draft_sections"]["sec_1"],"旧第一章")
        self.assertEqual(state,original)
        self.assertIn("sec_2",proposal["facts"][0]["related_sections"])
        self.assertEqual(proposal["critic_feedback"][0]["resolved_section_ids"],["sec_1"])
        self.assertEqual(proposal["critic_feedback"][0]["writer_status"],"addressed")
        self.assertEqual(revision_evidence_ids(state,state["critic_feedback"]),["fact_001"])

    def test_invalid_batch_never_mutates_original(self):
        for case in ("unknown", "duplicate", "missing_response", "unknown_evidence", "bad_location"):
            state,result,packet=fixture(); original=copy.deepcopy(state)
            if case=="unknown": result["revised_sections"][0]["section_id"]="other"
            if case=="duplicate": result["revised_sections"]*=2
            if case=="missing_response": result["issue_responses"]=[]
            if case=="unknown_evidence": result["revised_sections"][0]["claims"][0]["evidence_ids"]=["hidden"]
            if case=="bad_location": result["issue_responses"][0]["locations"][0]["revised_quote"]="不存在"
            with self.subTest(case=case), self.assertRaises(ValueError):
                apply_revision(state,result,state["critic_feedback"],packet)
            self.assertEqual(state,original)

    async def test_revision_synthesizes_only_after_valid_batch(self):
        state,result,packet=fixture()
        writer=make_writer(result)
        async def synth(candidate):
            candidate["final_report"]="新首尾"+candidate["draft_sections"]["sec_2"]
        writer._synthesize_report=AsyncMock(side_effect=synth)
        await writer._revise_report(state)
        writer._synthesize_report.assert_awaited_once()
        prompt=writer.call_llm.call_args.kwargs["user_prompt"]
        self.assertEqual(prompt.count("旧第一章"),1)
        self.assertEqual(prompt.count("旧第二章"),1)
        self.assertNotIn("key_points",prompt)
        self.assertIn("新首尾",state["final_report"])

    async def test_synthesis_failure_keeps_original(self):
        state,result,packet=fixture(); original=copy.deepcopy(state)
        writer=make_writer(result); writer._synthesize_report=AsyncMock(side_effect=ValueError("首尾失败"))
        with self.assertRaisesRegex(ValueError,"首尾失败"):
            await writer._revise_report(state)
        self.assertEqual(state,original)

    def test_deferred_issue_not_marked_done(self):
        state,result,packet=fixture()
        result["revised_sections"]=[]
        result["issue_responses"][0].update(status="deferred_to_synthesis", locations=[])
        proposal,_=apply_revision(state,result,state["critic_feedback"],packet)
        self.assertEqual(proposal["critic_feedback"][0]["writer_status"],"deferred_to_synthesis")
        proposal["report_synthesis"]={"executive_summary":"新首尾","conclusions":[],"outlook":""}
        record_synthesis_responses(proposal, {"issue_responses":[]}, proposal["writer_synthesis_feedback"], {})
        self.assertEqual(proposal["critic_feedback"][0]["writer_status"],"not_reported")


class GPTTests(unittest.IsolatedAsyncioTestCase):
    async def test_payload_and_usage(self):
        writer = test_Writer显式上下文.WriterContextTests().writer()
        writer.model = "gpt-6-astra"
        usage = SimpleNamespace(prompt_tokens=12, completion_tokens=24, total_tokens=36)
        create = AsyncMock(side_effect=[sdk_stream('{"ok":true}', usage), sdk_stream("截断", usage, finish="length")])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        with patch("service.gpt_agent.create_gpt_client", return_value=client), patch(
            "service.qwen_token_counter.get_qwen_token_counter", return_value=CharCounter()
        ):
            self.assertEqual(await writer.call_llm("系统", "问题", max_tokens=100), '{"ok":true}')
            self.assertEqual(writer.last_finish_reason, "stop")
            self.assertEqual(writer.llm_total_tokens, 36)
            with self.assertRaisesRegex(ValueError, "GPT响应未完整完成：length") as failure:
                await writer.call_llm("系统", "问题", max_tokens=100)
        self.assertIs(type(failure.exception), ValueError)
        payload = create.await_args_list[0].kwargs
        self.assertEqual(payload["max_completion_tokens"], 100)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", payload)
        self.assertFalse(payload["store"])

    async def test_gpt_and_summary_use_different_clients(self):
        writer = test_Writer显式上下文.WriterContextTests().writer()
        stream = sdk_stream("GPT 正文")
        create = AsyncMock(return_value=stream)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        kwargs = {"model": "gpt-6-astra", "messages": [], "max_tokens": 100, "temperature": 0.3}
        with patch("service.gpt_agent.create_gpt_client", return_value=client) as gpt_factory:
            response = await writer._request_completion(kwargs)
            self.assertEqual(response.content, "GPT 正文")
            self.assertEqual(create.await_args.kwargs, writer._trace_request(kwargs))
            self.assertNotIn("response_format", create.await_args.kwargs)
            stream.close.assert_awaited_once()
            client.close.assert_awaited_once()
            writer.client.chat.completions.create.assert_not_awaited()
            await writer._request_completion({**kwargs, "model": "qwen-plus"})
            writer.client.chat.completions.create.assert_awaited_once()
            self.assertEqual(writer.client.chat.completions.create.await_args.kwargs, {
                **kwargs, "model": "qwen-plus", "stream": True, "stream_options": {"include_usage": True},
            })
            gpt_factory.assert_called_once()
            create.assert_awaited_once()


class RevisionRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_rebuilds_revision_without_history_after_synthesis_failure(self):
        from langgraph.graph import StateGraph, START, END
        from langgraph.checkpoint.memory import InMemorySaver
        state,result,_=fixture()
        writer=make_writer(result, result)
        calls=[]
        async def synth(candidate):
            calls.append('synthesis')
            if len(calls)==1: raise RuntimeError('注入首尾中断')
            candidate['final_report']='恢复后完整报告'
        writer._synthesize_report=synth
        builder=StateGraph(dict)
        async def run(value):
            return await writer._revise_report(value)
        builder.add_node('revision',run)
        builder.add_edge(START,'revision');builder.add_edge('revision',END)
        graph=builder.compile(checkpointer=InMemorySaver())
        config={'configurable':{'thread_id':'修订产物恢复'}}
        with self.assertRaisesRegex(RuntimeError,'注入首尾中断'):
            await graph.ainvoke(state,config)
        saved = (await graph.aget_state(config)).values
        self.assertEqual(saved["draft_sections"], state["draft_sections"])
        self.assertFalse(saved.get("writer_feedback_responses"))
        final=await graph.ainvoke(None,config)
        self.assertEqual(final['final_report'],'恢复后完整报告')
        self.assertEqual(writer.call_llm.await_count, 2)
        first, resumed = writer.call_llm.await_args_list
        self.assertEqual(first.kwargs["user_prompt"], resumed.kwargs["user_prompt"])
        self.assertEqual(len(final['writer_feedback_responses']),1)
        self.assertEqual(final['draft_sections']['sec_1'],'旧第一章')
