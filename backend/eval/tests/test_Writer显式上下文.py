"""Writer只发送显式材料，保留全文、要点和原始调用归档。"""
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch, AsyncMock
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "test")]
from test_智能体独立历史 import MemoryStore, CharCounter, make_agent
from service.agent_history import HistoryScope, bind_agent_history
from service.deep_research_v2.agents.writer import LeadWriter
from service.agent_context import ContextBudgetExceeded

class WriterContextTests(unittest.IsolatedAsyncioTestCase):
    def writer(self):
        writer = LeadWriter.__new__(LeadWriter)
        writer.__dict__.update(make_agent("LeadWriter").__dict__)
        return writer

    async def test_history_and_summary_never_sent_or_generated(self):
        store = MemoryStore()
        scope = HistoryScope(store, "写作输入", "会话", None, node="write")
        await store.append(scope, "LeadWriter", "llm_input", {"content": "不应发送的历史" * 30000}, "old")
        await store.append(scope, "LeadWriter", "llm_output", {"content": "旧输出"}, "old")
        writer = self.writer()
        with patch("service.agent_context.get_qwen_token_counter", return_value=CharCounter()), patch("service.agent_context.summarize_history", new_callable=AsyncMock) as summary, patch("service.deep_research_v2.agents.base.record_llm_call"), patch("service.deep_research_v2.agents.base.flush_pending"), bind_agent_history(scope):
            await writer.call_llm("当前规则", "用户要求、大纲、证据、前序正文")
        summary.assert_not_awaited()
        self.assertEqual(writer.client.chat.completions.create.call_args.kwargs["messages"], [{"role":"system","content":"当前规则"},{"role":"user","content":"用户要求、大纲、证据、前序正文"}])
        self.assertEqual(len([r for r in (await store.load(scope,"LeadWriter"))["messages"] if r["kind"]=="llm_output"]),2)

    def test_full_prior_chapters_without_points_or_internal_outline(self):
        state={"query":"比较要求", "outline":[{"id":"a","title":"第一章","internal":"不应发送"},{"id":"b","title":"第二章"},{"id":"c","title":"第三章"}],"draft_sections":{"a":"完整正文"*2000+"尾部必须保留","b":"当前旧稿","c":"后续旧稿"}}
        prompt=LeadWriter._writing_context(state,"b")
        self.assertIn(state["draft_sections"]["a"],prompt)
        self.assertNotIn("当前旧稿",prompt)
        self.assertNotIn("后续旧稿",prompt)
        self.assertNotIn("不应发送",prompt)
        self.assertNotIn("key_points",prompt)
        self.assertIn("第三章",prompt)
        self.assertIn("后续旧稿",LeadWriter._writing_context(state))

    async def test_over_budget_raises_without_summary_or_truncation(self):
        writer=self.writer()
        scope=HistoryScope(MemoryStore(),"输入超限","会话",None,node="write")
        with patch("service.agent_context.get_qwen_token_counter",return_value=CharCounter()), patch("service.agent_context.scoped_input_budget",return_value=10), bind_agent_history(scope), self.assertRaises(ContextBudgetExceeded):
            await writer.call_llm("规则","完整正文"*100)
        writer.client.chat.completions.create.assert_not_awaited()
