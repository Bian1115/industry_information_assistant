"""受控时钟验证四阶段超过旧时限仍完成，显式限时仍有效；不联网。"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'app'))
from service.deep_research_v2 import runtime_budget, stage_runtime

STAGES = {'ChiefArchitect': ('init', 180), 'DataAnalyst': ('analyzing', 300),
          'CodeWizard': ('coding', 180), 'CriticMaster': ('reviewing', 300)}


class FourStageBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, name, seconds, limit=None):
        clock = [0.0]
        agent = SimpleNamespace(name=name, llm_total_tokens=0, llm_call_count=0)
        work = {}
        async def action(state):
            # 测试动作推进执行器的模拟时钟，不实际等待，也不向模型发送数据。
            clock[0] += seconds
            agent.llm_total_tokens += 100
            agent.llm_call_count += 1
            return state
        config = {'RESEARCH_TOTAL_BUDGET_SECONDS': '0', 'RESEARCH_MAX_LLM_TOKENS': '0'}
        if limit is not None:
            config[f'RESEARCH_BUDGET_{name.upper()}_SECONDS'] = str(limit)
        with patch.dict(os.environ, config, clear=True), \
             patch.object(stage_runtime, 'time', SimpleNamespace(monotonic=lambda: clock[0])), \
             patch.object(stage_runtime, 'is_research_cancelled', return_value=False):
            execute = stage_runtime.make_execute_stage(
                task_id='四阶段不限时机制验证', session_id='离线会话', agents_of=lambda _: agent)
            return await execute(action, work, STAGES[name][0])

    async def test_each_default_stage_exceeds_old_limit_and_records_usage(self):
        for name, (_, old_limit) in STAGES.items():
            with self.subTest(agent=name):
                result = await self.execute(name, old_limit + 601)
                budget = result['runtime_budget']
                self.assertEqual(budget['elapsed_seconds'], old_limit + 601)
                stats = budget['phases'][name]
                self.assertEqual(stats['limit_seconds'], 0)
                self.assertTrue(stats['runs'][0]['completed'])
                self.assertEqual(stats['runs'][0]['llm_tokens'], 100)
                self.assertEqual(stats['runs'][0]['llm_calls'], 1)

    async def test_explicit_limits_still_reject_each_stage(self):
        for name, (_, old_limit) in STAGES.items():
            with self.subTest(agent=name):
                with self.assertRaisesRegex(stage_runtime.StageBudgetExceeded, f'{name} 阶段超过 {old_limit}s'):
                    await self.execute(name, old_limit + 1, limit=old_limit)

    def test_defaults_and_repository_configuration_agree(self):
        backend = Path(__file__).resolve().parents[2]
        with patch.dict(os.environ, {}, clear=True):
            for name in STAGES:
                self.assertEqual(runtime_budget.phase_budget_seconds(name), 0)
        for filename in ('.env', '.env.example'):
            values = dict(line.split('=', 1) for line in (backend / filename).read_text().splitlines()
                          if '=' in line and not line.lstrip().startswith('#'))
            for name in STAGES:
                self.assertEqual(values[f'RESEARCH_BUDGET_{name.upper()}_SECONDS'], '0')


if __name__ == '__main__':
    unittest.main()
