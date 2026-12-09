"""恢复依赖、派生索引及真实PostgreSQL提交窗口；不调用外部模型。"""
import asyncio
from copy import deepcopy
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
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql
from psycopg import sql
from psycopg.conninfo import make_conninfo
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver, build_pool, checkpoint_database_url
from service.deep_research_v2.storage_reconciliation import StorageCoordinator, StorageConsistencyError, digest, PROTOCOL
from service.deep_research_v2.budget_ledger import PostgresRuntimeBudget
from service.deep_research_v2.graph import build_graph, graph_config, pack_state
from service.deep_research_v2.service import DeepResearchV2Service
from service.research_events import TaskLease
from models.chat import ChatSession, ChatMessage
from models.task import Task, TaskEvent
from models.agent_history import AgentContext, AgentMessage
from models.research_budget import ResearchBudget, ResearchBudgetAttempt, ResearchBudgetCall
from test_单主链路图 import FakeAgent, make_agents, passthrough_stage
from test_Writer章节检查点 import Scenario, initial_state


def snapshot(research, config=None, next_nodes=("write",)):
    return SimpleNamespace(values={"research": research}, config=config or {}, next=next_nodes, tasks=())






@unittest.skipUnless(os.getenv("RUN_STORAGE_RECONCILIATION_PG") == "1", "仅在专用隔离schema运行器中启用")
class PostgreSQLReconciliation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.schema = "storage_reconcile_test_" + uuid.uuid4().hex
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
        self.task_id, self.message_id = str(uuid.uuid4()), uuid.uuid4()
        now = datetime.now(timezone.utc)
        self.lease = TaskLease(self.task_id, str(self.sid), "隔离测试执行器", 1, (now + timedelta(minutes=10)), str(self.uid))
        from 阶段3测试数据 import seed_task
        with self.factory() as db:
            task = seed_task(db, task_id=self.task_id, session_id=self.sid, user_id=self.uid,
                status="running", owner_id=self.lease.owner_id, fencing_token=1, lease_until=self.lease.lease_until)
            self.turn_id = task.turn_id
            context = AgentContext(task_id=self.task_id, agent_name="LeadWriter", context_key="main")
            db.add(context); db.flush()
            db.add(AgentMessage(id=self.message_id, context_id=context.id, task_id=self.task_id, seq=1,
                kind="output", call_id=uuid.uuid4(), invocation_id=uuid.uuid4(), node="research", payload={"observed":1}, content_hash=digest({"observed":1})))
            db.commit()
        from test_大纲证据状态 import material, add
        from service.deep_research_v2.state import GRAPH_VERSION
        self.state, source = material()
        add(self.state, source)
        source.pop('content');source.pop('sentence_index')
        self.state.update(storage_protocol=PROTOCOL,graph_version=GRAPH_VERSION,status='running')
        self.storage = StorageCoordinator(self.pool, self.task_id, lease=self.lease)
        self.saver = LeaseFencedPostgresSaver(self.pool, lease=self.lease)
        self.saver.storage_coordinator = self.storage
        self.budget = PostgresRuntimeBudget(self.pool, self.lease)
        self.attempt, _ = await self.budget.begin({"_node":"write", "node_attempts":{"write":1}}, "writing", "LeadWriter")
        self.call = await self.budget.reserve(self.attempt, "模拟模型", 120)
        self.state["runtime_budget"] = {"ledger_version":1}
        self.sealed = await self.storage.seal(self.state, node="research")

    def audit_schema(self,status):
        path=os.getenv("STORAGE_RECONCILIATION_AUDIT")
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

    async def put(self, value=None):
        cp = empty_checkpoint()
        cp["channel_values"] = {"research": value if value is not None else self.sealed}
        cp["channel_versions"] = {"research":"1"}
        config={"configurable":{"thread_id":self.task_id,"checkpoint_ns":""}}
        return await self.saver.aput(config, cp, {"source":"input", "step":0, "parents":{}}, {"research":"1"})

    async def inspect(self, value=None, **kwargs):
        return await self.storage.inspect(snapshot(value if value is not None else self.sealed), **kwargs)

    async def test_manifest_commits_and_late_budget_settlement_remains_valid(self):
        config = await self.put()
        await self.budget.complete(self.attempt, self.call, {"total_tokens":80})
        saved = await self.saver.aget_tuple(config)
        self.assertEqual(saved.checkpoint["channel_values"]["research"], self.sealed)
        self.assertFalse((await self.inspect())["blocked"])

    async def test_history_delete_between_seal_and_commit_rolls_back_checkpoint(self):
        async with self.pool.connection() as conn:
            await conn.execute("DELETE FROM agent_messages WHERE id=%s", (self.message_id,))
        with self.assertRaisesRegex(StorageConsistencyError, "Agent历史"):
            await self.put()
        self.assertIsNone(await self.saver.aget_tuple(graph_config(self.task_id)))

    async def test_deleted_budget_call_blocks_pending_write(self):
        config = await self.put()
        async with self.pool.connection() as conn:
            await conn.execute("DELETE FROM research_budget_calls WHERE call_id=%s", (self.call,))
        with self.assertRaisesRegex(StorageConsistencyError, "预算请求"):
            await self.saver.aput_writes(config, [("research", self.sealed)], "节点结果")
        self.assertEqual((await self.saver.aget_tuple(config)).pending_writes, [])

    async def test_valid_replacement_body_still_fails_manifest_hash(self):
        damaged=deepcopy(self.sealed)
        damaged['facts'][0]['content']='篡改证据'
        self.assertTrue((await self.inspect(damaged))["blocked"])

    async def test_orphan_history_is_observation_not_node_completion(self):
        with self.factory() as db:
            old = db.get(AgentMessage, self.message_id)
            db.add(AgentMessage(context_id=old.context_id, task_id=self.task_id, seq=2, kind="output", call_id=uuid.uuid4(),
                invocation_id=uuid.uuid4(), node="write", payload={"report":"尚未提交"}, content_hash=digest({"report":"尚未提交"})))
            db.commit()
        result = await self.inspect()
        self.assertFalse(result["blocked"]); self.assertEqual(result["uncommitted_history_rows"],1)
        self.assertNotIn("final_report", self.sealed)
        self.assertEqual(self.sealed["status"], "running")

    async def test_event_gap_is_blocked_without_fabricating_events(self):
        with self.factory() as db:
            run = db.get(Task,self.task_id); run.next_event_seq=2
            db.add(TaskEvent(task_id=uuid.UUID(self.task_id), intent_id=uuid.uuid4(), seq=2,
                event_type="observation", payload={"content":"进度"})); db.commit()
        self.assertTrue((await self.inspect())["blocked"])

    async def test_cross_user_and_artifact_mutation_are_blocked(self):
        changed=deepcopy(self.sealed); changed["status"]="completed"
        self.assertTrue((await self.inspect(changed))["blocked"])
        changed=deepcopy(self.state); changed["raw_sources"][0]["snapshot_locator"]={"owner":str(uuid.uuid4()),"session_id":str(self.sid)}
        with self.assertRaisesRegex(StorageConsistencyError,"当前用户"):
            await self.storage.seal(changed)

    async def test_empty_missing_and_malformed_manifest_cannot_downgrade_to_legacy(self):
        for value in ({}, None, "损坏", {"kind":"research"}):
            with self.subTest(manifest=value):
                changed=deepcopy(self.sealed); changed["storage_manifest"]=value
                self.assertTrue((await self.inspect(changed))["blocked"])
        changed=deepcopy(self.sealed); changed.pop("storage_manifest")
        self.assertTrue((await self.inspect(changed))["blocked"])

    async def test_legacy_checkpoint_is_explicitly_partial_not_false_proof(self):
        old=deepcopy(self.state); old.pop("storage_protocol")
        result=await self.inspect(old)
        self.assertEqual(result["status"],"legacy_checked")
        self.assertTrue(result["legacy_limit"])

    async def test_settled_usage_cannot_be_reduced_after_checkpoint(self):
        await self.budget.complete(self.attempt,self.call,{"total_tokens":80})
        sealed=await self.storage.seal(self.state)
        async with self.pool.connection() as conn:
            await conn.execute("UPDATE research_budget_calls SET actual_tokens=1 WHERE call_id=%s",(self.call,))
        result=await self.inspect(sealed)
        self.assertTrue(result["blocked"])
        self.assertIn("预算请求",result["reason"])


    async def seed_graph(self, *, stop=False):
        from service.deep_research_v2.state import create_initial_state
        graph=build_graph(make_agents(),self.saver,task_id=self.task_id,user_id=str(self.uid),session_id=str(self.sid),
            execute_stage=passthrough_stage,storage_coordinator=self.storage,
            interrupt_before=["write"] if stop else None)
        state=create_initial_state("恢复依赖核对",str(self.sid),[])
        state=await self.storage.seal(state)
        await graph.ainvoke(pack_state(state),graph_config(self.task_id),durability="sync")
        return graph,None

    async def test_inline_checkpoint_mutation_blocks_resume(self):
        from service.deep_research_v2 import service as module
        _,rag=await self.seed_graph(stop=True)
        # 篡改检查点内证据的产物哈希会阻止恢复；无外部正文表依赖。
        graph,_=await self.seed_graph(stop=True)
        snapshot_=await graph.aget_state(graph_config(self.task_id))
        damaged=deepcopy(snapshot_.values['research']);damaged['query']='篡改问题'
        self.assertTrue((await self.storage.inspect(snapshot(damaged)))["blocked"])
    async def test_service_terminal_compensation_reconciles_then_delivers_without_agents(self):
        from service.deep_research_v2 import service as module
        _,rag=await self.seed_graph()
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
            state=await service.read_state(self.task_id)
        events=[c.to_wire() for c in chunks]
        # 恢复入口与生产 /resume 一致，传入任务自身的 turn_id；事件使用阶段 3 新 envelope。
        self.assertEqual([e["event_type"] for e in events],["storage_reconciled","task_completed"])
        self.assertEqual(state["storage_reconciliation"]["delivery"],"delivered")
        self.assertFalse(any(agent.calls for agent in agents.values()))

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
            self.assertIsNotNone(task.finished_at)

    async def test_pending_node_result_is_checked_and_resumed_without_rewriting(self):
        from service.deep_research_v2.state import create_initial_state
        class StopSaver(LeaseFencedPostgresSaver):
            stopped=False
            async def aput(inner, config, checkpoint, metadata, new_versions):
                if not inner.stopped and "branch:to:review" in checkpoint["channel_values"]:
                    inner.stopped=True
                    raise RuntimeError("注入节点结果已存但后继checkpoint未提交")
                return await super().aput(config, checkpoint, metadata, new_versions)
        saver=StopSaver(self.pool,lease=self.lease); saver.storage_coordinator=self.storage
        def graph_for(agents):
            return build_graph(agents,saver,task_id=self.task_id,user_id=str(self.uid),session_id=str(self.sid),
                execute_stage=passthrough_stage,storage_coordinator=self.storage)
        first=graph_for(make_agents())
        state=create_initial_state("待合并节点",str(self.sid),[])
        with self.assertRaisesRegex(RuntimeError,"后继checkpoint"):
            await first.ainvoke(pack_state(await self.storage.seal(state)),graph_config(self.task_id),durability="sync")
        snap=await first.aget_state(graph_config(self.task_id)); raw=await saver.aget_tuple(snap.config)
        self.assertTrue(any(ch=="research" for _,ch,_ in raw.pending_writes))
        self.assertFalse((await self.storage.inspect(snap,raw))["blocked"])
        damaged=deepcopy(raw)
        for _,channel,value in damaged.pending_writes:
            if channel=="research": value["final_report"]="篡改待合并正文"; break
        self.assertTrue((await self.storage.inspect(snap,damaged))["blocked"])
        agents=make_agents(); resumed=graph_for(agents)
        result=await resumed.ainvoke(None,graph_config(self.task_id),durability="sync")
        self.assertEqual(result["research"]["status"],"completed")
        self.assertEqual(agents["writer"].calls,[])

    async def test_saved_section_is_checked_and_reused_with_new_graph(self):
        scenario=Scenario(fail_section="sec_3")
        async def graph_for():
            return build_graph(make_agents(writer=scenario.writer()), self.saver, task_id=self.task_id,
                user_id=str(self.uid), session_id=str(self.sid), execute_stage=passthrough_stage,
                storage_coordinator=self.storage)
        first=await graph_for()
        state=initial_state()
        # 本用例把正文替换为 example.com 夹具，检索范围也须对应同一来源。
        state["allowed_domains"] = ["official.example.cn"]
        state=await self.storage.seal(state)
        with self.assertRaisesRegex(RuntimeError,"sec_3"):
            await first.ainvoke(pack_state(state), graph_config(self.task_id), durability="sync")
        snap=await first.aget_state(graph_config(self.task_id))
        raw=await self.saver.aget_tuple(snap.config)
        chapters=[v for _,ch,v in raw.pending_writes if ch=="__return__" and isinstance(v,dict) and v.get("version")==1]
        self.assertEqual(len(chapters),2)
        self.assertTrue(all(c.get("storage_manifest") for c in chapters))
        self.assertFalse((await self.storage.inspect(snap,raw))["blocked"])
        damaged=deepcopy(raw)
        for _,ch,value in damaged.pending_writes:
            if ch=="__return__" and isinstance(value,dict) and value.get("version")==1:
                value["content"]="篡改章节"; break
        self.assertTrue((await self.storage.inspect(snap,damaged))["blocked"])
        resumed=await graph_for()
        result=await resumed.ainvoke(None, graph_config(self.task_id), durability="sync")
        self.assertEqual(result["research"]["status"],"completed")
        self.assertEqual(scenario.calls["sec_1"],1); self.assertEqual(scenario.calls["sec_2"],1)

    async def test_terminal_event_conflict_is_blocked(self):
        state=deepcopy(self.state); state.update(status="completed",final_report="真实报告")
        sealed=await self.storage.seal(state,node="finish")
        snap=snapshot(sealed, {"configurable":{"checkpoint_id":"终态编号"}}, ())
        self.assertEqual((await self.storage.inspect(snap))["delivery"],"pending")
        with self.factory() as db:
            event=TaskEvent(task_id=uuid.UUID(self.task_id), intent_id=uuid.uuid4(),seq=1,
                event_type="task_completed",payload={"checkpoint_id":"终态编号","final_report":"另一份报告"})
            db.add(event); db.flush()
            run=db.get(Task,self.task_id); run.delivered_event_id=event.intent_id
            run.final_checkpoint_id="终态编号"; run.next_event_seq=1; db.commit()
        self.assertTrue((await self.storage.inspect(snap))["blocked"])

    async def test_evidence_batch_can_commit_and_reject_tampered_response(self):
        artifact = await self.storage.seal({'version':1,'input_hash':'fixture','content':'{"facts":[]}'},
                                           self.state, node='extract:fixture', kind='evidence_batch')
        await self.put(artifact)
        damaged = deepcopy(artifact)
        damaged['content'] = '{"facts":["伪造"]}'
        with self.assertRaises(StorageConsistencyError):
            await self.put(damaged)


if __name__ == "__main__":
    unittest.main()
