# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""DeepResearch 服务入口：鉴权后的运行参数、图执行与内部事件输出。

执行器负责领取、续租和终态；服务保留图恢复、完整对账及幂等交付。
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

from service.research_control import (
    ResearchCancelledError,
    cancellation_context,
    create_cancellation_token,
    release_cancellation_token,
)
from service.research_events import (
    DEFAULT_LEASE_SECONDS,
    ResearchEventEnvelope,
    ResearchEventPersistenceError,
    ResearchEventRecorder,
    TaskLease,
    TaskLeaseLost,
)

from .delivery import ResearchDeliveryError, make_commit_result
from .graph import agents_by_phase, build_graph, create_agents, graph_config, pack_state
from .checkpointer import for_execution
from .budget_ledger import PostgresRuntimeBudget, read_runtime_budget
from .storage_reconciliation import StorageCoordinator, StorageConsistencyError, artifacts
from service.agent_history import PostgresAgentHistory
from .source_scope import configured_allowed_domains, normalize_allowed_domains
from .stage_runtime import LeaseLostDuringStage, StageBudgetExceeded, make_execute_stage
from .state import GRAPH_VERSION, create_initial_state

try:
    from config.llm_config import get_config
except ImportError:  # pragma: no cover - 兼容以 app 为根的导入
    from app.config.llm_config import get_config

try:
    from service.eval.tracer import flush_pending, trace_context
except ImportError:  # pragma: no cover - 评估模块缺失时退化为无埋点
    from contextlib import nullcontext

    def trace_context(**kwargs):
        return nullcontext()

    def flush_pending():
        pass

logger = logging.getLogger("DeepResearchV2Service")


class ResearchStateInterruptedError(RuntimeError):
    """图结束后仍有待执行节点；执行器以 research_interrupted 记录失败。"""


class LegacyRunNotResumableError(ValueError):
    """旧版本运行没有本图可用的检查点，必须由用户明确重新发起。"""


def _snapshot_resume_state(snapshot: Any) -> Dict[str, Any]:
    """区分图续跑与终态交付；空 next 可能仍有待合并的成功结果。"""
    research = (snapshot.values or {}).get("research") or {}
    pending_nodes = list(snapshot.next or ())
    saved_result_nodes = [
        task.name for task in getattr(snapshot, "tasks", ())
        if getattr(task, "result", None) is not None
        and getattr(task, "error", None) is None
        and not getattr(task, "interrupts", ())
    ]
    checkpoint_id = ((getattr(snapshot, "config", None) or {}).get("configurable") or {}).get("checkpoint_id")
    return {
        "pending_nodes": pending_nodes,
        "saved_result_nodes": saved_result_nodes,
        "resumable": bool(snapshot.values)
        and research.get("status") != "completed"
        and bool(pending_nodes or saved_result_nodes),
        # 只交付已提交的终态，不把尚待合并的 finish 输出当作终态检查点。
        "delivery_ready": bool(snapshot.values)
        and research.get("status") == "completed"
        and not pending_nodes
        and not getattr(snapshot, "tasks", ())
        and bool(checkpoint_id)
        and bool(str(research.get("final_report") or "").strip()),
    }


class DeepResearchV2Service:
    """唯一主链路的研究服务。"""

    def __init__(self, checkpointer: Any = None):
        """Args: checkpointer: 应用生命周期持有的 LangGraph saver。"""
        self.config = get_config()
        self.checkpointer = checkpointer

    # ------------------------------------------------------------------
    # 运行参数
    # ------------------------------------------------------------------
    def resolve_allowed_domains(
        self, allowed_domains: Optional[List[str]] = None
    ) -> List[str]:
        """默认全网；部署配置或请求可以指定网站范围。"""
        configured = configured_allowed_domains()
        if not allowed_domains:
            return configured
        requested = normalize_allowed_domains(allowed_domains)
        unknown = [d for d in requested if configured and d not in configured]
        if unknown:
            raise ValueError(f"以下网站不在后端允许的来源范围内: {unknown}")
        return requested

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    async def execute_leased(self, task, execution):
        """只消费执行器交付的任务；从同一 task_id 的已提交检查点自动恢复。"""
        from service.任务提交服务 import validated_input
        from service.任务执行上下文 import database_work
        from service.eval.tracer import drain_execution
        if self.checkpointer is None:
            raise RuntimeError('未注入 PostgreSQL 检查点')
        if execution.lease != task.lease or execution.attempt != task.attempt:
            raise ValueError('任务与执行上下文不符')
        payload = validated_input('research', task.input_payload)
        query, research_context = payload['query'], payload['research_context']
        allowed_domains = payload.get('allowed_domains')
        citation_verification = payload.get('citation_verification')
        critic_enabled = payload.get('critic_enabled')
        agent_compression = payload.get('agent_compression')
        task_id, session_id, user_id, turn_id = task.id, task.session_id, task.user_id, task.turn_id
        active_lease = execution.lease
        cancellation_token = execution.token
        recorder = ResearchEventRecorder(session_id=session_id, task_id=task_id,
            turn_id=turn_id, user_id=user_id, lease=active_lease)
        commit_result = make_commit_result(recorder=recorder, lease=active_lease, task_id=task_id,
            session_id=session_id, user_id=user_id, turn_id=turn_id)
        async def lease_valid():
            await execution.refresh()
            return True
        try:
            execution_checkpointer = for_execution(self.checkpointer, active_lease)
            execution_checkpointer.event_turn_id = turn_id
            budget_store = PostgresRuntimeBudget(execution_checkpointer.conn, active_lease)
            storage = StorageCoordinator(execution_checkpointer.conn, task_id, lease=active_lease)
            if storage is not None:
                execution_checkpointer.storage_coordinator = storage
            # 每个研究创建自己的 Agent 实例；共享的只有连接池等线程安全依赖。
            from copy import deepcopy
            agents = create_agents(deepcopy(self.config))
            for agent in agents.values():
                execution.add_closer(agent.client.close)
            execute_stage = make_execute_stage(
                task_id=task_id, session_id=session_id,
                check_lease=lease_valid, agents_of=agents_by_phase(agents),
                budget_store=budget_store,
            )
            graph = build_graph(
                agents, execution_checkpointer,
                task_id=task_id, user_id=user_id, session_id=session_id,
                execute_stage=execute_stage,
                history_store=PostgresAgentHistory(),
                history_fencing_token=active_lease.fencing_token,
                storage_coordinator=storage,
            )
            config = graph_config(task_id)

            delivery_snapshot = await graph.aget_state(config)
            resume = bool(delivery_snapshot.values)
            if not resume:
                delivery_snapshot = None
            if delivery_snapshot is not None and delivery_snapshot.values and delivery_snapshot.values.get("research", {}).get("graph_version") != GRAPH_VERSION:
                raise LegacyRunNotResumableError("旧证据协议的运行不能续跑，请新建研究；历史报告仍可查看")
            if delivery_snapshot is not None and storage is not None:
                raw = await execution_checkpointer.aget_tuple(delivery_snapshot.config or config)
                await storage.require_consistent(delivery_snapshot, raw)
                pending = [artifact for _, _, value in (raw.pending_writes if raw else []) for artifact in artifacts(value)]
                index_reconciliation = []
                # 索引修复不改变原始数据。修复后再校验，防止期间过期/被清理。
                audit = await storage.require_consistent(delivery_snapshot, raw)
                audit["indexes"] = index_reconciliation
                observation = await database_work(recorder.record, {
                    "type": "storage_reconciled", "task_id": task_id,
                    "content": "恢复依赖已核对", "storage_reconciliation": audit,
                })
                yield observation
            if delivery_snapshot is not None and delivery_snapshot.values and critic_enabled is not None:
                saved = delivery_snapshot.values["research"].get("critic_enabled", True)
                if saved != critic_enabled:
                    raise ValueError("恢复运行须沿用已保存的Critic开关；更改开关请新建运行")
            if delivery_snapshot is not None and _snapshot_resume_state(delivery_snapshot)["delivery_ready"]:
                # 图已完成：仅补做幂等交付，不进入 astream 或重新执行 Agent。
                await drain_execution(execution)
                execution.check()
                envelope = await database_work(commit_result, delivery_snapshot)
                yield envelope
            else:
                graph_input = await self._graph_input(
                    graph, config,
                    resume=resume, query=query, session_id=session_id,
                    research_context=research_context,
                    allowed_domains=allowed_domains,
                    citation_verification=citation_verification,
                    critic_enabled=critic_enabled,
                    agent_compression=agent_compression,
                    user_id=user_id, task_id=task_id,
                )
                if storage is not None and graph_input is not None:
                    graph_input["research"] = await storage.seal(graph_input["research"])
                start_event = await database_work(recorder.record, {
                    "type": "research_resumed" if resume else "research_start",
                    "attempt": task.attempt,
                    "query": query,
                    "task_id": task_id,
                    "session_id": session_id,
                    "graph_version": GRAPH_VERSION,
                    "allowed_domains": list(
                        (graph_input or {}).get("research", {}).get("allowed_domains")
                        or await self._resumed_domains(graph, config)
                    ),
                })
                yield start_event

                with trace_context(
                    session_id=session_id, user_id=user_id, query=query, task_id=task_id,
                ), cancellation_context(cancellation_token):
                    try:
                        from .checkpoint_events import committed_stream
                        stream = graph.astream(
                            graph_input,
                            config=config,
                            stream_mode="custom",
                            durability="sync",
                        )
                        async for envelope in committed_stream(
                            stream, recorder, execution_checkpointer, after_seq=start_event.seq,
                        ):
                            if execution.stop_reason == "lost":
                                raise TaskLeaseLost(
                                    f"run {task_id} 的执行租约续租失败"
                                )
                            yield envelope
                    finally:
                        flush_pending()

                snapshot = await graph.aget_state(config)
                if snapshot.next:
                    # 仍有待执行节点，不能宣布正常完成。
                    raise ResearchStateInterruptedError(
                        f"run {task_id} 仍有待执行节点: {snapshot.next}"
                    )
                await drain_execution(execution)
                execution.check()
                envelope = await database_work(commit_result, snapshot)
                yield envelope

        finally:
            # 执行器仍负责租约及终态；这里仅回收本次研究创建的所有模型客户端。
            await execution.close()

    # ------------------------------------------------------------------
    # 输入构造与状态读取
    # ------------------------------------------------------------------
    async def _graph_input(
        self,
        graph: Any,
        config: Dict[str, Any],
        *,
        resume: bool,
        query: str,
        session_id: str,
        research_context: Optional[Dict[str, Any]],
        allowed_domains: Optional[List[str]],
        user_id: Optional[str] = None,
        task_id: Optional[str] = None,
        citation_verification: Optional[Dict[str, Any]] = None,
        critic_enabled: Optional[bool] = None,
        agent_compression: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """首跑返回业务输入；技术中断后的续跑返回 None 以沿用执行位置。"""
        if not resume:
            from service.context_policy import selected_policy
            policy = selected_policy()
            if agent_compression is not None:
                policy = policy.with_agent_compression(agent_compression)
            context_policy = policy.snapshot()
            initial = create_initial_state(
                query, session_id,
                allowed_domains=self.resolve_allowed_domains(allowed_domains),
                research_context=research_context,
                max_iterations=self.config.research.max_iterations,
                max_total_searches=self.config.research.max_total_searches,
                critic_enabled=True if critic_enabled is None else critic_enabled,
            )
            initial["context_policy"] = context_policy
            from .citation_verification import resolve_citation_verification_options
            options = resolve_citation_verification_options(citation_verification)
            initial["citation_verification_config"] = options.model_dump()
            if options.scout_facts or options.report_claims:
                from service.context_policy import NLISettings, runtime_nli_settings
                # 与摘要开关独立，只共用已冻结的模型参数；缺失时使用固定默认参数。
                initial["citation_verification_settings"] = NLISettings.model_validate(
                    context_policy.get("config", {}).get("nli") or runtime_nli_settings().model_dump()
                ).model_dump()
            from .followup_context import (parent_artifacts, digest,
                SessionInheritanceSettings, planning_context)
            from service.session_task_service import (authorize_artifact, validate_decision,
                SessionTaskDecision, SessionTaskClarification, report_hash)
            from .session_task_execution import prepare_task
            inheritance = SessionInheritanceSettings.from_env()
            initial["session_inheritance_config"] = inheritance.model_dump()
            initial["session_inheritance_config_hash"] = digest(inheritance.model_dump())
            task = (research_context or {}).get("session_task")
            parent = None
            if task:
                if task.get("status") == "clarify":
                    raise SessionTaskClarification(task["clarification_question"])
                if task.get("status") == "ready":
                    selected = task.get("selected_artifact")
                    # 重建合法计划，不接收调用方绕过能力判断的execution_plan。
                    trace = (research_context or {}).get("task_trace") or {}
                    task = validate_decision({k: task[k] for k in SessionTaskDecision.model_fields if k in task},
                                             initial["original_query"], [selected] if selected else [],
                                             turn_id=trace.get("sentence_index", {}).get("turn_id"))
                    selected = task["selected_artifact"]
                    if selected:
                        if not inheritance.enabled:
                            raise SessionTaskClarification("当前关闭了会话成果继承，请开启后再修改旧报告。")
                        await asyncio.to_thread(authorize_artifact, user_id, session_id,
                                                selected["task_id"], selected["report_hash"])
                        parent_id = selected["task_id"]
                        parent = parent_artifacts(await graph.aget_state(graph_config(parent_id)), session_id)
                        if report_hash(parent["final_report"]) != selected["report_hash"]:
                            raise ValueError("目标报告的检查点与已交付内容不一致")
                        initial["parent_task_id"] = parent_id
                        initial["parent_report_hash"] = parent["report_hash"]
                        initial["parent_checkpoint_id"] = parent.get("checkpoint_id")
                        if allowed_domains is None and parent.get("allowed_domains"):
                            initial["allowed_domains"] = self.resolve_allowed_domains(parent["allowed_domains"])
                        initial["session_planning_context"] = planning_context(parent, parent_id, inheritance.planning_context_tokens)
                if task.get("topic_relation") == "new" or task.get("status") == "fallback":
                    initial["conversation_context"] = []
                prepare_task(initial, task, parent)
                initial["session_task"] = task
                initial["session_task_hash"] = digest(task)
                initial["session_task_metrics"] = (research_context or {}).get("task_metrics") or {}
            elif any((research_context or {}).get(key) for key in ("conversation_context", "is_follow_up")):
                raise SessionTaskClarification("追问须先由会话层构建并提交本轮任务，不能交由Architect解析旧契约。")
            return pack_state(initial)

        snapshot = await graph.aget_state(config)
        if not snapshot.values:
            raise LegacyRunNotResumableError(
                "没有可恢复的图状态；该运行属于旧版本，请重新发起研究"
            )
        research = snapshot.values.get("research") or {}
        if "pending_contract_update" in (research.get("research_contract") or {}):
            raise LegacyRunNotResumableError("检查点包含已停用的Architect旧追问契约更新，请先在会话层重新构建本轮任务")
        if agent_compression is not None:
            from service.context_policy import ContextPolicy
            saved = research.get("context_policy")
            if not saved or ContextPolicy.from_snapshot(saved).with_agent_compression(agent_compression).fingerprint != saved["config_hash"]:
                raise ValueError("恢复运行须沿用已保存的逐 Agent 压缩配置；更改配置请新建运行")
        if research.get("session_inheritance_config"):
            from .followup_context import SessionInheritanceSettings, digest
            SessionInheritanceSettings.model_validate(research["session_inheritance_config"])
            if digest(research["session_inheritance_config"]) != research.get("session_inheritance_config_hash"):
                raise ValueError("会话成果继承配置快照哈希不匹配")
        if critic_enabled is not None and (
            type(critic_enabled) is not bool
            or critic_enabled != research.get("critic_enabled", True)
        ):
            raise ValueError("恢复运行须沿用已保存的Critic开关；更改开关请新建运行")
        from .citation_verification import CitationVerificationOptions
        saved_options = CitationVerificationOptions.model_validate(research.get("citation_verification_config") or {})
        if saved_options.scout_facts or saved_options.report_claims:
            from service.context_policy import NLISettings
            NLISettings.model_validate(research.get("citation_verification_settings") or {})
        if citation_verification is not None and CitationVerificationOptions.model_validate(citation_verification) != saved_options:
            raise ValueError("恢复运行须沿用已保存的引用核验开关；更改开关请新建运行")
        if research.get("context_policy"):
            from service.context_policy import ContextPolicy
            ContextPolicy.from_snapshot(research["context_policy"]).require_supported()
        if research.get("session_task"):
            from .followup_context import digest
            if digest(research["session_task"]) != research.get("session_task_hash"):
                raise ValueError("会话任务决策快照哈希不匹配")
        saved_graph_version = str(research.get("graph_version") or "")
        # 完成事件与执行产物的事务协议要求新版状态，不从旧图静默续跑。
        legacy_router = research.get("router_config") or {}
        if legacy_router.get("enabled") or set(snapshot.next) & {"followup_route", "user_revision"}:
            raise LegacyRunNotResumableError("检查点包含已删除的追问路由，请重新发起研究")
        if saved_graph_version != GRAPH_VERSION:
            raise LegacyRunNotResumableError(
                f"检查点图版本 {research.get('graph_version')!r} 与当前 "
                f"{GRAPH_VERSION} 不一致，请重新发起研究"
            )
        resume_state = _snapshot_resume_state(snapshot)
        if not resume_state["resumable"]:
            if research.get("status") == "completed":
                raise ValueError("图已执行结束，应读取报告或补做幂等交付")
            raise ResearchStateInterruptedError(
                "研究尚未完成，但检查点没有待执行节点或可恢复的节点结果，请核查断点"
            )
        if not snapshot.next:
            # aget_state会应用pending writes并从next排除已有结果的节点，
            # 但尚未推进到下一步；空next不等于业务完成。由LangGraph恢复
            # 已保存的节点结果并调度后继节点，不重建输入或手工修改检查点。
            logger.info("恢复已保存的节点结果并推进后继节点: run=%s, nodes=%s",
                        task_id, resume_state["saved_result_nodes"])
        return None

    async def _resumed_domains(self, graph: Any, config: Dict[str, Any]) -> List[str]:
        """恢复时保持同一次运行的来源范围，不悄悄替换。"""
        snapshot = await graph.aget_state(config)
        return list((snapshot.values.get("research") or {}).get("allowed_domains") or [])

    async def read_state(self, task_id: str) -> Dict[str, Any]:
        """按 thread 读取最新检查点；调用方必须先完成 run 的归属校验。

        thread_id 只负责定位，不证明访问权限。
        """
        if self.checkpointer is None:
            raise RuntimeError("未注入 LangGraph 检查点")
        agents = create_agents(self.config)
        graph = build_graph(
            agents, self.checkpointer,
            task_id=task_id, user_id=None, session_id="",
            execute_stage=make_execute_stage(task_id=task_id, session_id=""),
        )
        try:
            snapshot = await graph.aget_state(graph_config(task_id))
        finally:
            await asyncio.gather(*(agent.client.close() for agent in agents.values()))
        research = dict((snapshot.values or {}).get("research") or {})
        reconciliation = {"status": "not_persistent", "blocked": False}
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        if isinstance(self.checkpointer, AsyncPostgresSaver):
            reconciliation = await StorageCoordinator(self.checkpointer.conn, task_id).inspect(
                snapshot, await self.checkpointer.aget_tuple(snapshot.config or graph_config(task_id)))
            live_budget = await read_runtime_budget(self.checkpointer.conn, task_id)
            if live_budget is not None:
                research["runtime_budget"] = live_budget
                # 已提交次数来自图检查点；实时预算包含正在执行的次数，不能混入。
                # 工作台用两者区分当前进度和已提交结果。
        resume_state = _snapshot_resume_state(snapshot)
        if research.get("graph_version") != GRAPH_VERSION:
            resume_state.update(resumable=False, delivery_ready=False)
        if reconciliation["blocked"]:
            resume_state.update(resumable=False, delivery_ready=False)
        return {
            "task_id": task_id,
            "exists": bool(snapshot.values),
            "graph_version": research.get("graph_version", ""),
            **resume_state,
            "storage_reconciliation": reconciliation,
            "phase": research.get("phase", ""),
            "status": research.get("status", ""),
            "completion_reason": research.get("completion_reason", ""),
            "iteration": research.get("iteration", 0),
            "runtime_budget": research.get("runtime_budget", {}),
            "quality_verdict": research.get("quality_verdict", "not_reviewed"),
            "citation_verification": research.get("citation_verification", {}),
            "scout_citation_verification": research.get("scout_citation_verification", {}),
            "citation_repair": research.get("citation_repair", {}),
            "citation_verification_config": research.get("citation_verification_config", {"scout_facts": False, "report_claims": False}),
            "allowed_domains": list(research.get("allowed_domains") or []),
            "final_report": research.get("final_report", ""),
            "outline": research.get("outline", []),
            "research": research,
        }


def create_service(checkpointer: Any = None) -> DeepResearchV2Service:
    """工厂函数：创建服务实例。"""
    return DeepResearchV2Service(checkpointer=checkpointer)
