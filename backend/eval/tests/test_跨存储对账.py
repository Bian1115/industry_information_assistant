"""真实 PostgreSQL 研究恢复、阶段重跑与补交付；不调用外部模型。"""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import uuid

BACKEND = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BACKEND / "app"), str(Path(__file__).parent)]
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql
from psycopg import sql
from psycopg.conninfo import make_conninfo
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver, build_pool, checkpoint_database_url
from service.deep_research_v2.graph import build_graph, graph_config, pack_state
from service.deep_research_v2.service import DeepResearchV2Service
from service.research_events import TaskLease
from models.chat import ChatSession, ChatMessage
from models.task import Task, TaskEvent
from models.agent_history import AgentContext, AgentMessage
from models.research_budget import ResearchBudget, ResearchBudgetAttempt, ResearchBudgetCall
from test_单主链路图 import FakeAgent, make_agents, passthrough_stage
from test_Writer章节检查点 import Scenario, initial_state

@unittest.skipUnless(os.getenv("RUN_RESEARCH_RECOVERY_PG") == "1", "仅在专用隔离schema运行器中启用")
class PostgreSQLResearchRecovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.schema = "研究恢复测试_" + uuid.uuid4().hex
        self.created=False
        self.addAsyncCleanup(self.cleanup_schema)
        self.admin_pool = build_pool(make_conninfo(checkpoint_database_url(), connect_timeout=5))
        await self.admin_pool.open(); await self.admin_pool.wait()
        async with self.admin_pool.connection() as conn:
            await conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
            self.created=True
            self.audit_schema("created")
        self.pool = build_pool(make_conninfo(checkpoint_database_url(), options="-c search_path=" + self.schema, connect_timeout=5))
        await self.pool.open(); await self.pool.wait()
        async with self.pool.connection() as conn:
            from models import User
            for model in (User, ChatSession, Task, ChatMessage, TaskEvent, AgentContext, AgentMessage,
                          ResearchBudget, ResearchBudgetAttempt, ResearchBudgetCall):
                await conn.execute(str(CreateTable(model.__table__).compile(dialect=postgresql.dialect())))
            await AsyncPostgresSaver(conn).setup()
        from sqlalchemy.engine import URL
        from psycopg.conninfo import conninfo_to_dict
        info = conninfo_to_dict(checkpoint_database_url())
        self.engine = create_engine(URL.create("postgresql+psycopg", username=info.get("user"), password=info.get("password"),
            host=info.get("host"), port=int(info.get("port", 5432)), database=info["dbname"]),
            connect_args={"options": "-c search_path=" + self.schema, "connect_timeout": 5})
        self.factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.uid, self.sid = uuid.uuid4(), uuid.uuid4()
        self.task_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self.lease = TaskLease(self.task_id, str(self.sid), "隔离测试执行器", 1, (now + timedelta(minutes=10)), str(self.uid))
        from 阶段3测试数据 import seed_task
        with self.factory() as db:
            task = seed_task(db, task_id=self.task_id, session_id=self.sid, user_id=self.uid,
                status="running", owner_id=self.lease.owner_id, fencing_token=1, lease_until=self.lease.lease_until)
            self.turn_id = task.turn_id
            db.commit()
        self.saver = LeaseFencedPostgresSaver(self.pool, lease=self.lease)

    def audit_schema(self,status):
        path=os.getenv("RESEARCH_RECOVERY_AUDIT")
        if path:
            with Path(path).open("a") as stream:
                stream.write(json.dumps({"test":self.id(),"schema":self.schema,"status":status},ensure_ascii=False)+"\n")

    async def cleanup_schema(self):
        if hasattr(self, "engine"): self.engine.dispose()
        if hasattr(self, "pool"): await self.pool.close()
        if hasattr(self, "admin_pool") and self.created:
            async with self.admin_pool.connection() as conn:
                await conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
                self.audit_schema("cleaned")
        if hasattr(self,"admin_pool"):
            await self.admin_pool.close()

    async def seed_graph(self, *, stop=False):
        from service.deep_research_v2.state import create_initial_state
        graph=build_graph(make_agents(),self.saver,task_id=self.task_id,user_id=str(self.uid),session_id=str(self.sid),
            execute_stage=passthrough_stage,
            interrupt_before=["write"] if stop else None)
        state=create_initial_state("研究恢复测试",str(self.sid),[])
        await graph.ainvoke(pack_state(state),graph_config(self.task_id),durability="sync")
        return graph

    async def test_service_terminal_compensation_delivers_without_agents(self):
        from service.deep_research_v2 import service as module
        graph=await self.seed_graph()
        terminal=await graph.aget_state(graph_config(self.task_id))
        agents=make_agents()
        service=DeepResearchV2Service(LeaseFencedPostgresSaver(self.pool))
        with patch.object(module,"create_agents",return_value=agents), patch("core.database.SessionLocal",self.factory):
            from service.任务执行器 import ClaimedTask
            from service.任务执行上下文 import TaskExecution, bind_execution
            from service.research_control import ResearchCancellationToken
            for agent in agents.values(): agent.client=SimpleNamespace(close=AsyncMock())
            task=ClaimedTask(self.task_id,str(self.sid),str(self.uid),str(self.turn_id),'research',
                {'query':'补交付','research_context':{}},1,self.lease)
            execution=TaskExecution(self.lease,1,token=ResearchCancellationToken(task.id,task.session_id))
            with bind_execution(execution):
                chunks=[c async for c in service.execute_leased(task,execution)]
            retry_execution=TaskExecution(self.lease,1,token=ResearchCancellationToken(task.id,task.session_id))
            with bind_execution(retry_execution):
                repeated=[c async for c in service.execute_leased(task,retry_execution)]
        events=[c.to_wire() for c in chunks]
        # 恢复入口与生产 /resume 一致，传入任务自身的 turn_id；事件使用阶段 3 新 envelope。
        self.assertEqual([e["event_type"] for e in events],["task_completed"])
        self.assertEqual([c.event_type for c in repeated],["task_completed"])
        self.assertEqual(repeated[0].intent_id,chunks[0].intent_id)
        self.assertEqual(repeated[0].seq,chunks[0].seq)
        self.assertFalse(any(agent.calls for agent in agents.values()))
        # 测试从数据库回读已提交的回答、完成事件和任务指针，核对两次补交付的结果。
        checkpoint_id=terminal.config["configurable"]["checkpoint_id"]
        report=terminal.values["research"]["final_report"].strip()
        with self.factory() as db:
            task=db.get(Task,uuid.UUID(self.task_id))
            messages=db.scalars(select(ChatMessage).where(
                ChatMessage.task_id==task.id,ChatMessage.role=="assistant")).all()
            completed=db.scalars(select(TaskEvent).where(
                TaskEvent.task_id==task.id,TaskEvent.event_type=="task_completed")).all()
            self.assertEqual(len(messages),1)
            self.assertEqual(messages[0].content.strip(),report)
            self.assertEqual(len(completed),1)
            self.assertEqual(str(completed[0].intent_id),chunks[0].intent_id)
            self.assertEqual(completed[0].payload["checkpoint_id"],checkpoint_id)
            self.assertEqual(completed[0].payload["final_report"].strip(),report)
            self.assertEqual(task.status,"completed")
            self.assertEqual(task.delivered_event_id,completed[0].intent_id)
            self.assertEqual(task.final_checkpoint_id,checkpoint_id)

    async def test_service_failure_records_error_on_task(self):
        """研究失败时，错误代码和原因写入任务行，而不只是 error 事件（Claude 阶段3验收补充）。"""
        from service.deep_research_v2 import service as module
        await self.seed_graph(stop=True)
        def broken_writer(state):
            raise ValueError("模拟写作失败")
        agents=make_agents(writer=FakeAgent("LeadWriter", broken_writer))
        service=DeepResearchV2Service(LeaseFencedPostgresSaver(self.pool))
        with patch.object(module,"create_agents",return_value=agents), patch("core.database.SessionLocal",self.factory):
            from service.任务执行器 import ClaimedTask, TaskExecutor
            from service.任务执行上下文 import TaskExecution
            from service.research_control import ResearchCancellationToken
            for agent in agents.values(): agent.client=SimpleNamespace(close=AsyncMock())
            task=ClaimedTask(self.task_id,str(self.sid),str(self.uid),str(self.turn_id),'research',
                {'query':'继续','research_context':{}},1,self.lease)
            execution=TaskExecution(self.lease,1,token=ResearchCancellationToken(task.id,task.session_id))
            await TaskExecutor(service.checkpointer).run_claimed_task(task,execution)
        with self.factory() as db:
            task=db.get(Task,uuid.UUID(self.task_id))
            self.assertEqual(task.status,"failed")
            self.assertEqual(task.error_code,"task_execution_failed")
            self.assertIn("模拟写作失败",task.error_message)
            self.assertIsNone(task.owner_id)
            self.assertIsNone(task.lease_until)
            self.assertIsNotNone(task.finished_at)

    async def test_pending_node_result_resumes_without_rewriting(self):
        from service.deep_research_v2.state import create_initial_state
        class StopSaver(LeaseFencedPostgresSaver):
            stopped=False
            async def aput(inner, config, checkpoint, metadata, new_versions):
                if not inner.stopped and "branch:to:review" in checkpoint["channel_values"]:
                    inner.stopped=True
                    raise RuntimeError("注入节点结果已存但后继checkpoint未提交")
                return await super().aput(config, checkpoint, metadata, new_versions)
        saver=StopSaver(self.pool,lease=self.lease)
        def graph_for(agents):
            return build_graph(agents,saver,task_id=self.task_id,user_id=str(self.uid),session_id=str(self.sid),
                execute_stage=passthrough_stage)
        first=graph_for(make_agents())
        state=create_initial_state("待合并节点",str(self.sid),[])
        with self.assertRaisesRegex(RuntimeError,"后继checkpoint"):
            await first.ainvoke(pack_state(state),graph_config(self.task_id),durability="sync")
        snap=await first.aget_state(graph_config(self.task_id)); raw=await saver.aget_tuple(snap.config)
        self.assertTrue(any(ch=="research" for _,ch,_ in raw.pending_writes))
        agents=make_agents(); resumed=graph_for(agents)
        result=await resumed.ainvoke(None,graph_config(self.task_id),durability="sync")
        self.assertEqual(result["research"]["status"],"completed")
        self.assertEqual(agents["writer"].calls,[])

    async def test_unfinished_write_restarts_from_stage_entry_in_new_graph(self):
        scenario=Scenario(fail_section="sec_3")
        async def graph_for():
            return build_graph(make_agents(writer=scenario.writer()), self.saver, task_id=self.task_id,
                user_id=str(self.uid), session_id=str(self.sid), execute_stage=passthrough_stage)
        first=await graph_for()
        state=initial_state()
        # 本用例把正文替换为 example.com 夹具，检索范围也须对应同一来源。
        state["allowed_domains"] = ["official.example.cn"]
        with self.assertRaisesRegex(RuntimeError,"sec_3"):
            await first.ainvoke(pack_state(state), graph_config(self.task_id), durability="sync")
        snap=await first.aget_state(graph_config(self.task_id))
        raw=await self.saver.aget_tuple(snap.config)
        self.assertEqual(snap.next, ("write",))
        self.assertEqual(snap.values["research"]["draft_sections"], {})
        self.assertFalse(any(channel == "__return__" for _,channel,_ in raw.pending_writes))
        resumed=await graph_for()
        result=await resumed.ainvoke(None, graph_config(self.task_id), durability="sync")
        self.assertEqual(result["research"]["status"],"completed")
        self.assertEqual(scenario.calls, {"sec_1": 2, "sec_2": 2, "sec_3": 2, "synthesis": 1})

if __name__ == "__main__":
    unittest.main()
