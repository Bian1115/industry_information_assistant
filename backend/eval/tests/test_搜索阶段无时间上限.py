"""用受控时钟验证取消搜索阶段限时，不实际等待900秒或调用外部服务。"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'app'))
from service.deep_research_v2 import runtime_budget, stage_runtime


class SearchStageBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, seconds, phase_limit=0):
        clock = [0.0]
        agent = SimpleNamespace(name='DeepScout', llm_total_tokens=0, llm_call_count=0)
        work = {'runtime_budget': {'phase_limits': {'DeepScout': phase_limit}}}
        async def action(state):
            clock[0] += seconds
            agent.llm_call_count += 1
            agent.llm_total_tokens += 100
            return state
        with patch.object(stage_runtime, 'time', SimpleNamespace(monotonic=lambda: clock[0])), \
             patch.object(stage_runtime, 'is_research_cancelled', return_value=False), \
             patch.dict(os.environ, {'RESEARCH_TOTAL_BUDGET_SECONDS': '2400', 'RESEARCH_MAX_LLM_TOKENS': '0'}):
            execute = stage_runtime.make_execute_stage(
                task_id='搜索限时离线测试', session_id='搜索限时离线会话', agents_of=lambda _: agent)
            return await execute(action, work, 'researching')

    async def test_zero_stage_limit_allows_901_seconds_and_keeps_accounting(self):
        result = await self.execute(901)
        budget = result['runtime_budget']
        self.assertEqual(budget['elapsed_seconds'], 901)
        self.assertEqual(budget['phases']['DeepScout']['limit_seconds'], 0)
        attempt = budget['phases']['DeepScout']['runs'][0]
        self.assertTrue(attempt['completed'])
        self.assertEqual(attempt['llm_tokens'], 100)

    async def test_total_limit_still_stops_an_unlimited_stage(self):
        with self.assertRaisesRegex(stage_runtime.StageBudgetExceeded, '2400s 总预算'):
            await self.execute(2401)

    async def test_explicit_phase_limit_still_stops_execution(self):
        with self.assertRaisesRegex(stage_runtime.StageBudgetExceeded, '900s 预算'):
            await self.execute(901, phase_limit=900)

    def test_defaults_and_zero_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime_budget.phase_budget_seconds('DeepScout'), 0)
            self.assertEqual(runtime_budget.phase_budget_seconds('LeadWriter'), 0)
            self.assertEqual(runtime_budget.total_budget_seconds(), 0)
        with patch.dict(os.environ, {'RESEARCH_BUDGET_DEEPSCOUT_SECONDS': '0'}):
            self.assertEqual(runtime_budget.phase_budget_seconds('DeepScout'), 0)


if __name__ == '__main__':
    unittest.main()
