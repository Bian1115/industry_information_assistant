"""验证调用编号、真实 LangGraph 续跑、历史查询及索引迁移。"""

import asyncio
import io
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import sessionmaker

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "app")]

from core.time_utils import utc_now
from models.agent_history import AgentMessage
from service import research_events
from service.agent_history import AgentHistoryError, HistoryScope, PostgresAgentHistory, content_hash
from service.deep_research_v2 import 调用回放 as replay
from service.deep_research_v2.graph import GraphState, graph_config, make_node
from service.deep_research_v2.state import create_initial_state
from test_空库基线迁移 import migrated_database
from 阶段3测试数据 import seed_task


INDEX = "ix_agent_messages_task_call_kind"
INDEX_COLUMNS = ["task_id", "call_id", "kind"]


def test_call_ids_repeat_only_for_the_same_task_node_and_step(monkeypatch):
    def run(task_id, node, step):
        monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": step}})
        with replay.bind_replay(task_id, node) as context:
            assert context.stage_key == f"{node}:{step}"
            return [replay.next_call_id("llm", "DeepScout"), replay.next_call_id("tool", "web_read")]

    task_id = str(uuid4())
    original = run(task_id, "search", 2)
    assert original == run(task_id, "search", 2)
    assert all(UUID(call_id).version == 5 for call_id in original)
    for other in (run(task_id, "search", 3), run(task_id, "analyze", 2), run(str(uuid4()), "search", 2)):
        assert set(original).isdisjoint(other)
    with replay.call_scope("图外调用"):
        first, second = [UUID(replay.next_call_id("llm", "DeepScout")) for _ in range(2)]
    assert first != second and first.version == second.version == 4


@pytest.mark.asyncio
async def test_parallel_scopes_keep_separate_sequences_and_share_hit_counts(monkeypatch):
    monkeypatch.setattr(replay, "get_config", lambda: {"metadata": {"langgraph_step": 4}})
    task_id = str(uuid4())

    async def collect(scope):
        with replay.call_scope(scope):
            first = replay.next_call_id("tool", "web_read")
            await asyncio.sleep(0)
            replay.record_hit("tool")
            with replay.call_scope("子任务"):
                nested = replay.next_call_id("llm", "摘要")
                replay.record_hit("llm")
            second = replay.next_call_id("tool", "web_read")
        return first, nested, second

    with replay.bind_replay(task_id, "search"):
        first, second = await asyncio.gather(collect("甲"), collect("乙"))
        assert len(set(first + second)) == 6
        assert replay.hits() == {"llm": 2, "tool": 2}
    with replay.bind_replay(task_id, "search"):
        assert await collect("乙") == second
        assert await collect("甲") == first
    assert replay.hits() == {"llm": 0, "tool": 0}
    assert replay.input_digest({"b": 2, "a": 1}) == content_hash({"a": 1, "b": 2})


@pytest.mark.asyncio
async def test_make_node_rebinds_same_step_after_real_langgraph_failure():
    task_id, session_id = str(uuid4()), str(uuid4())
    observed = []

    async def execute_stage(action, state, phase):
        step = get_config()["metadata"]["langgraph_step"]
        call_id = replay.next_call_id("llm", "测试智能体")
        observed.append((state["_node"], step, call_id))
        return await action(state)

    async def action(state):
        if state["_node"] == "search" and len(observed) == 2:
            raise RuntimeError("模拟节点中断")
        return state

    builder = StateGraph(GraphState)
    for node, phase in [("plan", "init"), ("search", "researching"), ("analyze", "analyzing")]:
        builder.add_node(node, make_node(action, phase, node, task_id=task_id, user_id=None,
                                         session_id=session_id, execute_stage=execute_stage))
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "search")
    builder.add_edge("search", "analyze")
    builder.add_edge("analyze", END)
    flow = builder.compile(checkpointer=InMemorySaver())
    config = graph_config(task_id)
    state = create_initial_state("测试问题", session_id, [])
    with pytest.raises(RuntimeError, match="模拟节点中断"):
        await flow.ainvoke({"research": state}, config)
    assert UUID(replay.next_call_id("llm", "图外")).version == 4
    await flow.ainvoke(None, config)
    assert [(node, step) for node, step, _ in observed] == [
        ("plan", 1), ("search", 2), ("search", 2), ("analyze", 3),
    ]
    assert observed[1] == observed[2]
    assert len({call_id for _, _, call_id in observed}) == 3
    assert all(UUID(call_id).version == 5 for _, _, call_id in observed)


@pytest.fixture
def offline_history(monkeypatch):
    sessions = MagicMock()
    db = sessions.begin.return_value.__enter__.return_value
    store = PostgresAgentHistory(sessions)
    scope = HistoryScope(store, str(uuid4()), str(uuid4()), str(uuid4()), fencing_token=1)
    run = SimpleNamespace(user_id=scope.user_id, session_id=scope.session_id, fencing_token=1, status="running")
    monkeypatch.setattr(research_events, "lock_task", Mock(return_value=run))
    context = SimpleNamespace(id=uuid4())
    return store, scope, db, context


@pytest.mark.asyncio
@pytest.mark.parametrize(("input_kind", "result_kind", "group"), [
    ("llm_input", "llm_output", "outputs"),
    ("tool_input", None, None),
    ("tool_input", "tool_error", "errors"),
])
async def test_find_call_groups_input_output_and_error(offline_history, input_kind, result_kind, group):
    store, scope, db, context = offline_history
    call_id = uuid4()
    invocation_id = UUID(scope.invocation_id)
    expected = {"inputs": [], "outputs": [], "errors": []}
    rows = []
    for kind, bucket in [(input_kind, "inputs"), (result_kind, group)]:
        if kind is not None:
            payload = {"内容": kind}
            digest = content_hash(payload)
            rows.append((kind, invocation_id, payload, digest))
            expected[bucket].append({"invocation_id": str(invocation_id), "payload": payload, "content_hash": digest})
    db.execute.side_effect = [Mock(**{"scalar_one_or_none.return_value": context}), rows]
    assert await store.find_call(scope, "DeepScout", call_id) == expected

    context_query, call_query = [call.args[0] for call in db.execute.call_args_list]
    dialect = postgresql.dialect()
    assert set(context_query.compile(dialect=dialect).params.values()) == {UUID(scope.task_id), "DeepScout", "main"}
    compiled = call_query.compile(dialect=dialect)
    assert "ORDER BY agent_messages.seq" in str(compiled)
    assert set(compiled.params["kind_1"]) == {
        "llm_input", "llm_output", "llm_error", "tool_input", "tool_output", "tool_error",
    }
    assert {compiled.params[key] for key in ("task_id_1", "call_id_1", "context_id_1")} == {
        UUID(scope.task_id), call_id, context.id,
    }


@pytest.mark.asyncio
async def test_find_call_rejects_wrong_owner_session_and_lease_before_query(offline_history):
    store, scope, db, _ = offline_history
    for denied in [replace(scope, user_id=str(uuid4())), replace(scope, session_id=str(uuid4()))]:
        with pytest.raises(PermissionError):
            await store.find_call(denied, "DeepScout", uuid4())
    with pytest.raises(AgentHistoryError, match="租约"):
        await store.find_call(replace(scope, fencing_token=2), "DeepScout", uuid4())
    db.execute.assert_not_called()


@pytest.mark.asyncio
async def test_find_call_missing_context_does_not_create_one(offline_history):
    store, scope, db, _ = offline_history
    db.execute.return_value.scalar_one_or_none.return_value = None
    assert await store.find_call(scope, "DeepScout", uuid4()) == {"inputs": [], "outputs": [], "errors": []}
    db.execute.assert_called_once()
    assert isinstance(db.execute.call_args.args[0], sa.sql.Select)


@pytest.mark.asyncio
async def test_find_call_reads_only_matching_records_in_temporary_postgres(migrated_database):
    engine, _ = migrated_database
    sessions = sessionmaker(bind=engine)
    store = PostgresAgentHistory(sessions)
    with sessions.begin() as db:
        task = seed_task(db, status="running", owner_id="测试执行器", fencing_token=1,
                         lease_until=utc_now() + timedelta(minutes=5))
        scope = HistoryScope(store, str(task.id), str(task.session_id), str(task.user_id), fencing_token=1)
        other_task = seed_task(db, session_id=task.session_id, user_id=task.user_id, status="running",
                               owner_id="测试执行器", fencing_token=1, lease_until=task.lease_until)
        other_scope = replace(scope, task_id=str(other_task.id))

    complete, pending, failed = (str(uuid4()) for _ in range(3))
    retry = replace(scope, invocation_id=str(uuid4()))
    expected = {}
    for attempt, agent, kind, call_id, value in [
        (scope, "DeepScout", "llm_input", complete, "请求"),
        (scope, "DeepScout", "llm_request", complete, "供应商请求审计"),
        (scope, "DeepScout", "llm_error", complete, "第一次调用失败"),
        (retry, "DeepScout", "llm_input", complete, "重试请求"),
        (retry, "DeepScout", "llm_output", complete, "结果"),
        (scope, "DeepScout", "tool_input", pending, "等待返回"),
        (scope, "DeepScout", "tool_input", failed, "工具请求"),
        (scope, "DeepScout", "tool_error", failed, "工具失败"),
        (scope, "LeadWriter", "llm_output", complete, "另一智能体"),
        (replace(scope, context_key="其他子任务"), "DeepScout", "llm_output", complete, "另一子任务"),
    ]:
        row = await store.append(attempt, agent, kind, {"内容": value}, call_id)
        expected[value] = {key: row[key] for key in ("invocation_id", "payload", "content_hash")}

    assert await store.find_call(retry, "DeepScout", complete) == {
        "inputs": [expected["请求"], expected["重试请求"]], "outputs": [expected["结果"]],
        "errors": [expected["第一次调用失败"]],
    }
    assert await store.find_call(scope, "DeepScout", pending) == {
        "inputs": [expected["等待返回"]], "outputs": [], "errors": [],
    }
    assert await store.find_call(scope, "DeepScout", failed) == {
        "inputs": [expected["工具请求"]], "outputs": [], "errors": [expected["工具失败"]],
    }
    assert await store.find_call(other_scope, "DeepScout", complete) == {"inputs": [], "outputs": [], "errors": []}
    for denied in [replace(scope, user_id=str(uuid4())), replace(scope, session_id=str(uuid4()))]:
        with pytest.raises(PermissionError):
            await store.find_call(denied, "DeepScout", complete)
    with pytest.raises(AgentHistoryError, match="租约"):
        await store.find_call(replace(scope, fencing_token=2), "DeepScout", complete)


def test_index_migration_generates_postgresql_upgrade_and_downgrade_sql():
    script = ScriptDirectory(str(BACKEND / "alembic"))
    migration = script.get_revision("20261218_0002").module
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="postgresql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        migration.upgrade()
        migration.downgrade()
    assert output.getvalue().split() == (
        f"CREATE INDEX {INDEX} ON agent_messages (task_id, call_id, kind); DROP INDEX {INDEX};"
    ).split()
    index = next(index for index in AgentMessage.__table__.indexes if index.name == INDEX)
    assert list(index.columns.keys()) == INDEX_COLUMNS


def test_index_upgrade_and_downgrade_in_temporary_postgres(migrated_database):
    engine, config = migrated_database

    def indexes():
        return {index["name"]: index["column_names"] for index in sa.inspect(engine).get_indexes("agent_messages")}

    assert indexes()[INDEX] == INDEX_COLUMNS
    command.downgrade(config, "20261204_0001")
    try:
        assert INDEX not in indexes()
        assert indexes()["ix_agent_messages_task_id"] == ["task_id"]
    finally:
        command.upgrade(config, "head")
    assert indexes()[INDEX] == INDEX_COLUMNS
