"""不发外部请求：验证查询确实进入工具，以及检查点中的累计次数不会丢失。"""
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
from config.llm_config import ResearchConfig
from service.deep_research_v2.agents.scout import DeepScout
from service.deep_research_v2.state import create_initial_state


def scout(limit=0):
    agent = DeepScout.__new__(DeepScout)
    agent.name = "DeepScout"
    agent.logger = logging.getLogger("test.search")
    agent._max_total_searches = limit
    agent.tool_definitions = {"web_search": object()}
    agent.tool_runtime = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(value=[])))
    agent.add_message = lambda *args: None
    return agent


class UnlimitedSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_more_than_twenty_queries_reach_tool_and_resume_keeps_count(self):
        agent = scout()
        state = create_initial_state("主题", "测试", allowed_domains=[])
        for i in range(25):
            await agent._execute_search(f"主题 {i}", state=state)
        # JSON 往返模拟保存到检查点后重新加载，新的默认配置不能覆盖本轮冻结值。
        resumed = json.loads(json.dumps(state))
        other = scout(limit=2)
        await other._execute_search("恢复后补搜", state=resumed)
        self.assertEqual(agent.tool_runtime.execute.await_count, 25)
        self.assertEqual(other.tool_runtime.execute.await_count, 1)
        self.assertEqual(resumed["search_budget"]["used"], 26)
        self.assertEqual(len(resumed["search_budget"]["queries"]), 26)
        self.assertIsNone(resumed["search_budget"]["remaining"])
        self.assertFalse(resumed["search_budget"]["exhausted"])

    async def test_prior_explicit_limit_still_stops_after_resume(self):
        agent = scout()
        state = create_initial_state("主题", "测试", allowed_domains=[], max_total_searches=1)
        await agent._execute_search("第一次", state=state)
        await agent._execute_search("第二次", state=json.loads(json.dumps(state)))
        self.assertEqual(agent.tool_runtime.execute.await_count, 1)

    async def test_site_only_and_compound_queries_reach_tool_unchanged(self):
        agent = scout()
        for query in ["site:anthropic.com/en/api/messages-streaming", 'site:example.org "Streamable HTTP" -SSE']:
            await agent._execute_search(query, state={"allowed_domains": []})
            self.assertEqual(agent.tool_runtime.execute.call_args.args[1]["query"], query)

    def test_configuration_zero_is_unlimited_and_positive_limit_not_capped_at_twenty(self):
        for value in (0, 37):
            with self.subTest(value=value), patch.dict(os.environ, {"RESEARCH_MAX_TOTAL_SEARCHES": str(value)}):
                self.assertEqual(ResearchConfig().max_total_searches, value)

    def test_restored_usage_is_not_clipped_to_limit(self):
        state = {"search_budget": {"limit": 20, "used": 25}}
        budget = scout()._normalize_search_budget(state)
        self.assertEqual(budget["used"], 25)
        self.assertTrue(budget["exhausted"])


if __name__ == "__main__":
    unittest.main()
