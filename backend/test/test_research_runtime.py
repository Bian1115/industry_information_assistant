"""3-8 项改造的无网络回归测试。"""

import asyncio
import copy
import json
import os
import sys
import types
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

from pydantic import BaseModel
from test_流式步骤4模型调用 import sdk_stream


APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from service.context_compaction import compact_messages
from service.research_control import (
    ResearchCancellationToken,
    ResearchCancelledError,
    cancellation_context,
)
from config.llm_config import get_config
from service.deep_research_v2.state import GRAPH_VERSION
from service.任务执行器 import claim_next_task
from service.research_events import task_event
from service.research_events import (
    ResearchEventPersistenceError,
    ResearchEventRecorder,
    TaskLease,
    TaskLeaseConflict,
    TaskLeaseLost,
    make_research_event,
    release_task_lease,
    replay_events,
)
from service.tool_runtime import (
    ToolCallContext,
    ToolDefinition,
    ToolErrorCode,
    ToolRisk,
    ToolRuntime,
    ToolRuntimeError,
)


class SearchArgs(BaseModel):
    query: str
    count: int = 5


class ToolRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_validates_and_executes(self):
        async def handler(args, context):
            return {"query": args.query, "count": args.count}

        result = await ToolRuntime().execute(
            ToolDefinition("search", "test", SearchArgs, handler),
            {"query": "保险", "count": 3},
        )
        self.assertEqual(result.value, {"query": "保险", "count": 3})
        self.assertGreaterEqual(result.duration_ms, 0)

    async def test_rejects_invalid_arguments_before_handler(self):
        called = False

        async def handler(args, context):
            nonlocal called
            called = True

        with self.assertRaises(ToolRuntimeError) as caught:
            await ToolRuntime().execute(
                ToolDefinition("search", "test", SearchArgs, handler),
                {"count": 3},
            )
        self.assertEqual(caught.exception.code, ToolErrorCode.INVALID_ARGUMENTS.value)
        self.assertFalse(called)


    async def test_timeout_and_approval_are_fail_closed(self):
        async def slow_handler(args, context):
            await asyncio.sleep(1)

        with self.assertRaises(ToolRuntimeError) as timeout:
            await ToolRuntime().execute(
                ToolDefinition("slow", "test", SearchArgs, slow_handler, timeout_seconds=0.01),
                {"query": "x"},
            )
        self.assertEqual(timeout.exception.code, ToolErrorCode.TIMEOUT.value)

        with self.assertRaises(ToolRuntimeError) as approval:
            await ToolRuntime().execute(
                ToolDefinition(
                    "write",
                    "test",
                    SearchArgs,
                    slow_handler,
                    risk=ToolRisk.WRITE,
                ),
                {"query": "x"},
            )
        self.assertEqual(approval.exception.code, ToolErrorCode.APPROVAL_REQUIRED.value)

    async def test_local_cancellation_stops_before_execution(self):
        token = ResearchCancellationToken(task_id="run-1", session_id="session-1")
        token.cancel()
        called = False

        async def handler(args, context):
            nonlocal called
            called = True

        with self.assertRaises(ToolRuntimeError) as caught:
            await ToolRuntime().execute(
                ToolDefinition("search", "test", SearchArgs, handler),
                {"query": "x"},
                ToolCallContext(cancellation_token=token),
            )
        self.assertEqual(caught.exception.code, ToolErrorCode.CANCELLED.value)
        self.assertFalse(called)


class LlmCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_failure_switches_to_fallback_model(self):
        import httpx
        from openai import APITimeoutError
        from service.deep_research_v2.agents import base as base_module
        from service.deep_research_v2.agents.base import BaseAgent

        requested_models = []
        requested_max_tokens = []

        class Completions:
            async def create(self, **kwargs):
                requested_models.append(kwargs["model"])
                requested_max_tokens.append(kwargs["max_tokens"])
                if len(requested_models) == 1:
                    raise APITimeoutError(request=httpx.Request("POST", "https://example.test"))
                return sdk_stream("ok")

        class DummyAgent(BaseAgent):
            async def process(self, state):
                return state

        agent = DummyAgent.__new__(DummyAgent)
        agent.name = "Dummy"
        agent.model = "primary-model"
        agent.logger = __import__("logging").getLogger("test.llm-fallback")
        agent.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))

        env = {
            "LLM_AGENT_MAX_ATTEMPTS": "2",
            "LLM_FALLBACK_MODEL": "fallback-model",
            "LLM_MAX_OUTPUT_TOKENS": "3000",
        }
        with patch.dict(os.environ, env), \
             patch.object(base_module, "record_llm_call"), \
             patch.object(base_module, "flush_pending"), \
             patch.object(base_module.random, "uniform", return_value=0), \
             patch.object(base_module.asyncio, "sleep", return_value=None):
            result = await agent.call_llm("system", "user", json_mode=False)

        self.assertEqual(result, "ok")
        self.assertEqual(requested_models, ["primary-model", "fallback-model"])
        self.assertEqual(requested_max_tokens, [3000, 3000])

    async def test_async_llm_request_is_reaped_on_cancel(self):
        import logging
        from service.deep_research_v2.agents.base import BaseAgent

        cancelled = asyncio.Event()

        class Completions:
            async def create(self, **kwargs):
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

        class DummyAgent(BaseAgent):
            async def process(self, state):
                return state

        agent = DummyAgent.__new__(DummyAgent)
        agent.name = "Dummy"
        agent.model = "fake-model"
        agent.logger = logging.getLogger("test.llm-cancel")
        agent.client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=Completions())
        )
        token = ResearchCancellationToken("run-llm", "session-llm")

        async def cancel_soon():
            await asyncio.sleep(0.01)
            token.cancel()

        with cancellation_context(token):
            cancel_task = asyncio.create_task(cancel_soon())
            with self.assertRaises(ResearchCancelledError):
                await agent.call_llm("system", "user")
            await cancel_task

        self.assertTrue(cancelled.is_set())


class ContextCompactionTests(unittest.TestCase):
    def test_keeps_recent_turn_without_summarizing_older_turns(self):
        class FakeTokenCounter:
            @staticmethod
            def encode(text):
                return list(text or "")

            @staticmethod
            def decode(tokens):
                return "".join(tokens)

            @staticmethod
            def count_text(text):
                return len(text or "")

            @staticmethod
            def count_messages(messages):
                return sum(len(message.get("content", "")) for message in messages)

        messages = []
        for index in range(8):
            messages.extend([
                {"role": "user", "content": f"问题{index} " + "很长 " * 80},
                {"role": "assistant", "content": f"回答{index} " + "内容 " * 80},
            ])
        result = compact_messages(
            messages,
            token_limit=260,
            max_messages=8,
            token_counter=FakeTokenCounter(),
        )
        rendered = "\n".join(item["content"] for item in result.messages)

        self.assertLessEqual(result.compacted_tokens, 260)
        self.assertEqual(result.summarized_messages, 0)
        self.assertIn("问题7", rendered)
        self.assertIn("回答7", rendered)
        self.assertNotIn("较早对话摘要", rendered)
        self.assertNotIn("问题0", rendered)
        self.assertEqual([item["role"] for item in result.messages], ["user", "assistant"])

    def test_preserves_first_system_message_when_message_count_is_limited(self):
        class FakeTokenCounter:
            @staticmethod
            def encode(text):
                return list(text or "")

            @staticmethod
            def decode(tokens):
                return "".join(tokens)

            @staticmethod
            def count_text(text):
                return len(text or "")

            @staticmethod
            def count_messages(messages):
                return sum(len(message.get("content", "")) for message in messages)

        messages = [{"role": "system", "content": "必须保留的语义摘要"}]
        for index in range(6):
            messages.extend([
                {"role": "user", "content": f"问题{index}"},
                {"role": "assistant", "content": f"回答{index}"},
            ])

        result = compact_messages(
            messages,
            token_limit=1000,
            max_messages=4,
            token_counter=FakeTokenCounter(),
        )

        # 预算为四条也不必填满：语义摘要 + 最新完整问答，共三条。
        self.assertEqual(len(result.messages), 3)
        self.assertEqual(result.messages[0]["role"], "system")
        self.assertIn("必须保留的语义摘要", result.messages[0]["content"])
        self.assertEqual(result.messages[-1]["content"], "回答5")


class MultiTurnResearchContextTests(unittest.TestCase):
    def test_initial_state_uses_resolved_query_and_keeps_audit_context(self):
        from service.deep_research_v2.state import create_initial_state

        state = create_initial_state(
            "继续分析海外机会",
            "session-1",
            ["example.gov.cn"],
            research_context={
                "original_query": "继续分析海外机会",
                "resolved_query": "分析中国储能企业未来三年的海外机会",
                "conversation_context": [
                    {"role": "user", "content": "研究中国储能市场"},
                ],
                "is_follow_up": True,
            },
        )

        self.assertEqual(
            state["query"], "分析中国储能企业未来三年的海外机会"
        )
        self.assertEqual(state["original_query"], "继续分析海外机会")
        self.assertTrue(state["context_resolution"]["is_follow_up"])

    def test_planning_context_marks_history_as_non_evidence(self):
        from service.research_context_service import render_planning_context

        rendered = render_planning_context({
            "conversation_context": [
                {"role": "assistant", "content": "上一轮报告"},
            ],
        })

        self.assertIn("不是本轮事实证据", rendered)
        self.assertIn("上一轮报告", rendered)


    def test_architect_requires_current_run_fact_verification(self):
        from service.deep_research_v2.agents.architect import ChiefArchitect

        self.assertIn("所有影响研究结论的事实性内容", ChiefArchitect.PLANNING_PROMPT)
        self.assertIn("重新检索、交叉验证", ChiefArchitect.PLANNING_PROMPT)


class ResearchEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_sse_recording_has_monotonic_sequence_and_replay_shape(self):
        recorder = ResearchEventRecorder(
            session_id="session-1",
            task_id="run-1",
            turn_id=None,
            persist=False,
        )
        from service.deep_research_v2.研究流式输出 import DisplayItem
        first = recorder.record(task_event("run-1", 1, "item_started", query="市场"))
        stage = DisplayItem.stage({}, "run-1", "research")
        second = recorder.record(stage.event("item_started", phase="researching"))

        self.assertEqual([first.seq, second.seq], [1, 2])
        self.assertEqual(first.to_wire()["payload"], {"query": "市场", "task_attempt": 1})
        self.assertNotIn("query", first.to_wire())
        stored = types.SimpleNamespace(**{**first.model_dump(),
            "created_at": datetime.fromisoformat(first.created_at)})
        replayed = list(replay_events([stored]))
        self.assertEqual(replayed[0]["event_type"], "item_started")
        self.assertEqual(replayed[0]["seq"], 1)
        self.assertEqual(replayed[0]["payload"], {"query": "市场", "task_attempt": 1})

    async def test_service_transcript_snapshot_without_real_llm(self):
        from service.deep_research_v2 import service as module
        from langgraph.checkpoint.memory import InMemorySaver
        from 阶段4测试数据 import claimed, offline_graph
        from service.任务执行上下文 import bind_execution
        service=module.DeepResearchV2Service(InMemorySaver())
        task, execution=claimed()
        snapshot=types.SimpleNamespace(next=(),tasks=(),config={'configurable':{'checkpoint_id':'cp-1'}},
            values={'research':{'status':'completed','final_report':'报告','graph_version':GRAPH_VERSION}})
        graph=types.SimpleNamespace(aget_state=AsyncMock(return_value=snapshot))
        with patch.object(module,'build_graph',return_value=graph), patch.object(module,'create_agents',return_value={}), patch.object(module,'make_commit_result',return_value=lambda s:'完成'), offline_graph(service,{}),bind_execution(execution):
            events=[e async for e in service.execute_leased(task,execution)]
        self.assertTrue(events[0].payload['resumed'])
        self.assertEqual(events[1:], ['完成'])

    async def test_persistence_failure_closes_stream_without_sending_event(self):
        from service.deep_research_v2 import service as module
        from langgraph.checkpoint.memory import InMemorySaver
        from 阶段4测试数据 import claimed, offline_graph
        from service.任务执行上下文 import bind_execution
        service=module.DeepResearchV2Service(InMemorySaver())
        task,execution=claimed()
        graph=types.SimpleNamespace(aget_state=AsyncMock(return_value=types.SimpleNamespace(values={},next=())))
        with patch.object(module,'build_graph',return_value=graph),patch.object(module,'create_agents',return_value={}),patch.object(module,'make_commit_result'),offline_graph(service,{}),bind_execution(execution),patch.object(ResearchEventRecorder,'record',side_effect=ResearchEventPersistenceError('写入失败')):
            with self.assertRaises(ResearchEventPersistenceError):
                [e async for e in service.execute_leased(task,execution)]


@unittest.skipUnless(
    os.getenv("RUN_DB_INTEGRATION_TESTS") == "1",
    "set RUN_DB_INTEGRATION_TESTS=1 to exercise PostgreSQL",
)
class ResearchEventPostgreSQLTests(unittest.TestCase):
    def setUp(self):
        from core.database import SessionLocal
        from 阶段3测试数据 import seed_task
        with SessionLocal.begin() as db:
            task = seed_task(db)
            self.task_id, self.session_id, self.user_id = map(str, (task.id, task.session_id, task.user_id))

    def tearDown(self):
        from core.database import SessionLocal
        from models import User
        with SessionLocal.begin() as db:
            db.delete(db.get(User, uuid.UUID(self.user_id)))

    def test_concurrent_recording_allocates_unique_monotonic_sequences(self):
        from core.database import SessionLocal
        from models.task import TaskEvent

        lease = claim_next_task("research", "owner-a").lease
        recorder = ResearchEventRecorder(
            session_id=self.session_id,
            task_id=self.task_id,
            persist=True,
            user_id=self.user_id,
            lease=lease,
        )
        with ThreadPoolExecutor(max_workers=8) as pool:
            envelopes = list(pool.map(
                lambda index: recorder.record(task_event(self.task_id, 1, "item_started", index=index)),
                range(20),
            ))

        self.assertEqual(sorted(event.seq for event in envelopes), list(range(1, 21)))
        db = SessionLocal()
        try:
            rows = db.query(TaskEvent).filter(
                TaskEvent.task_id == self.task_id
            ).order_by(TaskEvent.seq).all()
            self.assertEqual([row.seq for row in rows], list(range(1, 21)))
        finally:
            db.close()
        self.assertTrue(release_task_lease(lease))

    def test_lease_conflict_and_fencing_reject_stale_writer(self):
        lease_a = claim_next_task("research", "owner-a").lease
        self.assertIsNone(claim_next_task("research", "owner-b"))

        self.assertTrue(release_task_lease(lease_a))
        lease_b = claim_next_task("research", "owner-b").lease
        self.assertGreater(lease_b.fencing_token, lease_a.fencing_token)

        stale = ResearchEventRecorder(
            session_id=self.session_id,
            task_id=self.task_id,
            persist=True,
            user_id=self.user_id,
            lease=lease_a,
        )
        with self.assertRaises(TaskLeaseLost):
            stale.record(task_event(self.task_id, 1, "item_started"))

        current = ResearchEventRecorder(
            session_id=self.session_id,
            task_id=self.task_id,
            persist=True,
            user_id=self.user_id,
            lease=lease_b,
        )
        self.assertEqual(current.record(task_event(self.task_id, 1, "item_started")).seq, 1)
        self.assertTrue(release_task_lease(lease_b))


# 阶段游标与旧工作流的精确续跑用例已删除：执行位置改由 LangGraph 检查点
# 负责，首跑/续跑、返工路由、空报告与预算恢复的覆盖见
# backend/eval/tests/test_单主链路图.py。


if __name__ == "__main__":
    unittest.main()
