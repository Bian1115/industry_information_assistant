"""验证不限整题时长时仍记账、可取消且保留阶段限制；不调用外部模型。"""

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[2]),
               str(Path(__file__).resolve().parents[2] / 'app')]

# R5：历史运行器导入随相关用例延后，避免阻塞生产用例收集。
from service.deep_research_v2 import runtime_budget, stage_runtime
from service.deep_research_v2.budget_ledger import PostgresRuntimeBudget


class TotalBudgetTests(unittest.IsolatedAsyncioTestCase):
    def test_total_budget_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime_budget.total_budget_seconds(), 0)
        for raw, expected in [('0', 0), ('2400', 2400), ('-1', 0), ('invalid', 0)]:
            with self.subTest(raw=raw), patch.dict(os.environ, {'RESEARCH_TOTAL_BUDGET_SECONDS': raw}):
                self.assertEqual(runtime_budget.total_budget_seconds(), expected)

    async def run_stage(self, work, agent_name, seconds, writer_limit=0):
        clock = [0.0]
        agent = SimpleNamespace(name=agent_name, llm_total_tokens=0, llm_call_count=0)

        async def action(state):
            clock[0] += seconds
            agent.llm_total_tokens += 100
            agent.llm_call_count += 1
            return state

        with patch.object(stage_runtime, 'time', SimpleNamespace(monotonic=lambda: clock[0])), \
             patch.object(stage_runtime, 'is_research_cancelled', return_value=False), \
             patch.dict(os.environ, {'RESEARCH_TOTAL_BUDGET_SECONDS': '0',
                                     'RESEARCH_BUDGET_DEEPSCOUT_SECONDS': '0',
                                     'RESEARCH_BUDGET_LEADWRITER_SECONDS': str(writer_limit),
                                     'RESEARCH_MAX_LLM_TOKENS': '0'}):
            execute = stage_runtime.make_execute_stage(
                task_id='整题不限时机制验证', session_id='离线会话', agents_of=lambda _: agent)
            return await execute(action, work, agent_name)

    async def test_long_search_then_writer_keeps_cumulative_accounting(self):
        # 执行器先完成超过旧40分钟总限额的搜索，再执行写作；两阶段消耗都须保留。
        work = await self.run_stage({}, 'DeepScout', 4001)
        work = await self.run_stage(work, 'LeadWriter', 500)
        budget = work['runtime_budget']
        self.assertEqual(budget['elapsed_seconds'], 4501)
        self.assertEqual(budget['total_limit_seconds'], 0)
        self.assertEqual(stage_runtime.consumed_tokens(work), 200)
        for name in ('DeepScout', 'LeadWriter'):
            self.assertTrue(budget['phases'][name]['runs'][0]['completed'])
            self.assertEqual(budget['phases'][name]['runs'][0]['llm_calls'], 1)

    async def test_writer_limit_still_rejects_and_records_failed_attempt(self):
        work = {'runtime_budget': {'elapsed_seconds': 4001}}
        with self.assertRaisesRegex(stage_runtime.StageBudgetExceeded, 'LeadWriter 阶段超过 600s'):
            await self.run_stage(work, 'LeadWriter', 601, writer_limit=600)
        self.assertEqual(work['runtime_budget']['elapsed_seconds'], 4602)
        attempt = work['runtime_budget']['phases']['LeadWriter']['runs'][0]
        self.assertFalse(attempt['completed'])
        self.assertEqual(attempt['llm_tokens'], 100)

    async def test_unlimited_writer_exceeds_old_limit_and_keeps_accounting(self):
        work = await self.run_stage({'runtime_budget': {'elapsed_seconds': 4001}},
                                    'LeadWriter', 1201)
        budget = work['runtime_budget']
        self.assertEqual(budget['elapsed_seconds'], 5202)
        self.assertEqual(budget['phases']['LeadWriter']['limit_seconds'], 0)
        attempt = budget['phases']['LeadWriter']['runs'][0]
        self.assertTrue(attempt['completed'])
        self.assertEqual(attempt['llm_tokens'], 100)

    def test_persisted_budget_admission_keeps_token_and_explicit_time_limits(self):
        budget = {'total_limit_seconds': 0, 'elapsed_seconds': 0,
                  'token_limit': 1000, 'charged_tokens': 200}
        PostgresRuntimeBudget._check(budget)
        budget['elapsed_seconds'] = 10000
        PostgresRuntimeBudget._check(budget, extra_tokens=800)
        with self.assertRaisesRegex(stage_runtime.StageBudgetExceeded, 'token预算不足'):
            PostgresRuntimeBudget._check(budget, extra_tokens=801)
        budget['total_limit_seconds'] = 2400
        with self.assertRaisesRegex(stage_runtime.StageBudgetExceeded, '累计时长预算已耗尽'):
            PostgresRuntimeBudget._check(budget)


class WaitingService:
    def __init__(self):
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.closed = False

    async def research(self, **kwargs):
        try:
            self.started.set()
            await self.release.wait()
            yield 'data: ' + json.dumps({'type': 'research_complete',
                                         'data': {'final_report': '完整正文'}}) + '\n\n'
        finally:
            self.closed = True


@unittest.skip("延后至阶段 4 后评测脚本改写（R5）")
class CollectorBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, service, timeout=0):
        return await drb.run_one(service, {'id': 1, 'prompt': '机制验证'},
                                 '整题不限时', '离线验证', timeout, True)

    async def test_zero_timeout_waits_for_report(self):
        service = WaitingService()
        task = asyncio.create_task(self.run_case(service))
        try:
            await asyncio.wait_for(service.started.wait(), timeout=1)
            self.assertFalse(task.done())
            service.release.set()
            record = await asyncio.wait_for(task, timeout=1)
            self.assertEqual(record['article'], '完整正文')
            self.assertIsNone(record['_meta']['error'])
            self.assertTrue(service.closed)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_unlimited_collector_can_be_cancelled_and_closes_stream(self):
        service = WaitingService()
        task = asyncio.create_task(self.run_case(service))
        try:
            await asyncio.wait_for(service.started.wait(), timeout=1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(service.closed)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_negative_timeout_is_rejected_before_starting_research(self):
        service = WaitingService()
        with self.assertRaisesRegex(ValueError, '不能为负数'):
            await self.run_case(service, timeout=-1)
        self.assertFalse(service.started.is_set())

    async def test_service_timeout_is_not_reported_as_zero_second_question_limit(self):
        class FailingService:
            async def research(self, **kwargs):
                raise TimeoutError('单次网络请求超时')
                yield

        record = await self.run_case(FailingService())
        self.assertEqual(record['article'], '')
        self.assertEqual(record['_meta']['error'], 'TimeoutError: 单次网络请求超时')


if __name__ == '__main__':
    unittest.main()
