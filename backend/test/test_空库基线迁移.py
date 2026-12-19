"""仅由本机操作者运行的 PostgreSQL 验收；不设置专用连接变量时跳过。

STAGE2_POSTGRES_ADMIN_URL 必须指向 postgres 管理库，账号须有建库权限。
测试只创建并删除自己生成的「阶段2验收_随机编号」库，不读写现有业务库。
"""
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import IntegrityError

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "app"))
from core.database import Base
from core.time_utils import utc_now
import models
from test_数据库重建阶段2 import APP_TABLES, LANGGRAPH_TABLES


def create_migrated_database():
    raw_url = os.getenv("STAGE2_POSTGRES_ADMIN_URL")
    if not raw_url:
        pytest.skip("未设置 STAGE2_POSTGRES_ADMIN_URL；PostgreSQL 验收须由 Claude 在本机执行")
    admin_url = sa.make_url(raw_url)
    if admin_url.get_backend_name() != "postgresql" or admin_url.database != "postgres":
        pytest.fail("专用验收连接必须指向 PostgreSQL 的 postgres 管理库")
    database_name = "阶段2验收_" + uuid4().hex[:12]
    admin = sa.create_engine(admin_url, isolation_level="AUTOCOMMIT")
    target = sa.create_engine(admin_url.set(database=database_name))
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    config.attributes["database_url"] = target.url.render_as_string(hide_password=False)
    quoted = admin.dialect.identifier_preparer.quote_identifier(database_name)
    created = False
    try:
        with admin.connect() as connection:
            connection.exec_driver_sql(f"CREATE DATABASE {quoted} TEMPLATE template0")
        created = True
        with target.connect() as connection:
            assert sa.inspect(connection).get_table_names() == []
        # 真正执行 Alembic；不使用 metadata.create_all 模拟迁移结果。
        command.upgrade(config, "head")
        yield target, config
    finally:
        target.dispose()
        try:
            if created:
                with admin.connect() as connection:
                    connection.execute(sa.text(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = :database AND pid <> pg_backend_pid()"
                    ), {"database": database_name})
                    connection.exec_driver_sql(f"DROP DATABASE {quoted}")
        finally:
            admin.dispose()


@pytest.fixture(scope="module")
def migrated_database():
    yield from create_migrated_database()


def test_empty_database_upgrade(migrated_database):
    engine, _ = migrated_database
    with engine.connect() as connection:
        assert connection.scalar(sa.text("SELECT version_num FROM alembic_version")) == "20261218_0002"


def test_alembic_check_has_no_difference(migrated_database):
    _, config = migrated_database
    command.check(config)


def test_exact_table_inventory(migrated_database):
    engine, _ = migrated_database
    with engine.connect() as connection:
        actual = set(sa.inspect(connection).get_table_names())
    assert actual == APP_TABLES | LANGGRAPH_TABLES | {"alembic_version"}
    assert len(actual) == 25  # 24 张业务表，加迁移登记表。


@pytest.fixture
def connection(migrated_database):
    engine, _ = migrated_database
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


def insert(connection, orm_model, /, **values):
    # 位置参数避免与 research_budget_calls.model 等同名列冲突。
    connection.execute(sa.insert(orm_model.__table__).values(**values))


def seed_task(connection, *, user_id=None, session_id=None):
    user_id = user_id or uuid4()
    session_id = session_id or uuid4()
    task_id, turn_id = uuid4(), uuid4()
    insert(connection, models.User, id=user_id, username=str(user_id),
           email=f"{user_id}@example.invalid", hashed_password="test")
    insert(connection, models.ChatSession, id=session_id, user_id=user_id)
    insert(connection, models.Task, id=task_id, session_id=session_id, user_id=user_id,
           input_payload={"query":"测试", "research_context":{}}, task_type="research", turn_id=turn_id, status="queued")
    insert(connection, models.ChatMessage, session_id=session_id, task_id=task_id,
           turn_id=turn_id, role="assistant", content="验收报告")
    return user_id, session_id, task_id, turn_id


def test_session_delete_cascades_in_postgresql(connection):
    user_id, session_id, task_id, _ = seed_task(connection)
    # 另一个用户的会话作为对照，必须保持不变。
    control_user, control_session, control_task, _ = seed_task(connection)
    context_id, attempt_id = uuid4(), str(uuid4())
    insert(connection, models.TaskEvent, task_id=task_id, intent_id=uuid4(), seq=1, event_type="task_completed", payload={})
    insert(connection, models.ResearchBudget, task_id=task_id, policy={}, baseline={})
    insert(connection, models.ResearchBudgetAttempt, attempt_id=attempt_id, task_id=task_id,
           owner_id="阶段2验收", fencing_token=1, node="test", phase="test", agent="test",
           started_at=utc_now(), lease_until=utc_now(), status="completed")
    insert(connection, models.ResearchBudgetCall, call_id=str(uuid4()), attempt_id=attempt_id,
           model="test", reserved_tokens=1, actual_tokens=1, status="completed")
    insert(connection, models.AgentContext, id=context_id, task_id=task_id, agent_name="test")
    insert(connection, models.AgentMessage, context_id=context_id, task_id=task_id, seq=1,
           kind="assistant", call_id=uuid4(), invocation_id=uuid4(), node="test",
           payload={}, content_hash="test")
    insert(connection, models.AgentRun, task_id=task_id, agent_name="test")
    insert(connection, models.SessionPurge, session_id=session_id, user_id=user_id, task_ids=[task_id],
           status="pending")
    knowledge_id = uuid4()
    insert(connection, models.KnowledgeBase, id=knowledge_id, user_id=user_id, name="保留知识库")
    insert(connection, models.Document, knowledge_base_id=knowledge_id, user_id=user_id, filename="保留文档")

    dependent = {
        "chat_messages": models.ChatMessage.task_id == task_id,
        "tasks": models.Task.id == task_id,
        "task_events": models.TaskEvent.task_id == task_id,
        "research_budgets": models.ResearchBudget.task_id == task_id,
        "research_budget_attempts": models.ResearchBudgetAttempt.task_id == task_id,
        "research_budget_calls": models.ResearchBudgetCall.attempt_id == attempt_id,
        "agent_contexts": models.AgentContext.task_id == task_id,
        "agent_messages": models.AgentMessage.task_id == task_id,
        "agent_runs": models.AgentRun.task_id == task_id,
    }
    def count(name, condition):
        return connection.scalar(sa.select(sa.func.count()).select_from(Base.metadata.tables[name]).where(condition))
    assert all(count(name, condition) == 1 for name, condition in dependent.items())
    # Core DELETE 直接交给 PostgreSQL，不经过 ORM 关系的删除逻辑。
    connection.execute(sa.delete(models.ChatSession.__table__).where(models.ChatSession.id == session_id))
    assert count("chat_sessions", models.ChatSession.id == session_id) == 0
    for name, condition in dependent.items():
        assert count(name, condition) == 0, name
    for name, condition in [
        ("users", models.User.id == user_id),
        ("session_purges", models.SessionPurge.session_id == session_id),
        ("knowledge_bases", models.KnowledgeBase.id == knowledge_id),
        ("documents", models.Document.knowledge_base_id == knowledge_id),
        ("users", models.User.id == control_user),
        ("chat_sessions", models.ChatSession.id == control_session),
        ("tasks", models.Task.id == control_task),
        ("chat_messages", models.ChatMessage.task_id == control_task),
    ]:
        assert count(name, condition) == 1, name


def test_task_delete_sets_message_reference_to_null(connection):
    _, session_id, task_id, _ = seed_task(connection)
    connection.execute(sa.delete(models.Task.__table__).where(models.Task.id == task_id))
    row = connection.execute(sa.select(models.ChatMessage.task_id).where(models.ChatMessage.session_id == session_id)).one()
    assert row.task_id is None


def test_task_and_summary_constraints(connection):
    user_id, session_id, _, turn_id = seed_task(connection)
    for values in [
        dict(turn_id=turn_id, status="queued", task_type="chat"),  # 同一轮不能重复提交。
        dict(turn_id=uuid4(), status="paused", task_type="research"),
        dict(turn_id=uuid4(), status="queued", task_type="unknown"),
    ]:
        with pytest.raises(IntegrityError), connection.begin_nested():
            insert(connection, models.Task, session_id=session_id, user_id=user_id, input_payload={"query":"测试","research_context":{}}, **values)
    for status in ("retry", "failed"):
        with pytest.raises(IntegrityError), connection.begin_nested():
            connection.execute(sa.update(models.ChatSession).where(models.ChatSession.id == session_id)
                               .values(semantic_context_status=status))


def test_database_defaults_for_raw_sql(connection):
    """原始 SQL 不写时间和计数字段也能插入；业务字段（状态、事件内容）必须显式提供。"""
    user_id, session_id, task_id, turn_id = seed_task(connection)
    task = connection.execute(sa.text(
        "SELECT attempt, interrupted_count, next_event_seq, fencing_token, created_at, updated_at FROM tasks WHERE id = :id"
    ), {"id": task_id}).one()
    assert (task.next_event_seq, task.fencing_token) == (0, 0)
    assert task.attempt == 0
    assert task.interrupted_count == 0
    assert task.created_at is not None and task.updated_at is not None

    connection.execute(sa.text(
        "INSERT INTO task_events (task_id, seq, intent_id, event_type, payload) VALUES (:task_id, 1, :intent_id, 'item_started', '{}')"
    ), {"task_id": task_id, "intent_id": uuid4()})
    event = connection.execute(sa.text(
        "SELECT attempt, created_at FROM task_events WHERE task_id = :task_id AND seq = 1"
    ), {"task_id": task_id, "intent_id": uuid4()}).one()
    assert event.attempt == 1 and event.created_at is not None

    # 状态没有默认值：漏写时数据库拒绝，而不是悄悄变成某个状态。
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(sa.text(
            "INSERT INTO tasks (id, session_id, user_id, task_type, turn_id, input_payload) "
            "VALUES (:id, :session_id, :user_id, 'chat', :turn_id, '{}')"
        ), {"id": uuid4(), "session_id": session_id, "user_id": user_id, "turn_id": uuid4()})
    # 输入没有默认值；提供 status 后单独验证缺 input 被拒绝。
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(sa.text(
            "INSERT INTO tasks (id,session_id,user_id,task_type,turn_id,status) "
            "VALUES (:id,:sid,:uid,'chat',:turn,'queued')"
        ), {'id': uuid4(), 'sid': session_id, 'uid': user_id, 'turn': uuid4()})
    # 事件内容没有默认值。
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(sa.text(
            "INSERT INTO task_events (task_id, seq, intent_id, event_type) VALUES (:task_id, 2, :intent_id, 'item_started')"
        ), {"task_id": task_id, "intent_id": uuid4()})


def test_same_transaction_messages_get_distinct_times(connection):
    """同一事务内先后写入的提问和回答，created_at 必须不同且保持写入顺序。"""
    _, session_id, _, _ = seed_task(connection)
    turn_id = uuid4()  # 新的一轮；seed_task 已占用原轮次的回答
    for role in ("user", "assistant"):
        connection.execute(sa.text(
            "INSERT INTO chat_messages (id, session_id, turn_id, role, content) "
            "VALUES (:id, :session_id, :turn_id, :role, '测试')"
        ), {"id": uuid4(), "session_id": session_id, "turn_id": turn_id, "role": role})
    rows = connection.execute(sa.text(
        "SELECT role, created_at FROM chat_messages WHERE session_id = :session_id AND role IN ('user', 'assistant') "
        "AND content = '测试' ORDER BY created_at"
    ), {"session_id": session_id}).all()
    assert [row.role for row in rows] == ["user", "assistant"]
    assert rows[0].created_at < rows[1].created_at


def test_intent_id_is_required_and_unique_within_task(connection):
    _, _, first, _ = seed_task(connection)
    _, _, second, _ = seed_task(connection)
    intent = uuid4()
    for task in (first, second):
        insert(connection, models.TaskEvent, task_id=task, seq=1, intent_id=intent,
               event_type="thought", payload={"content": "同一意图"})
    with pytest.raises(IntegrityError), connection.begin_nested():
        insert(connection, models.TaskEvent, task_id=first, seq=2, intent_id=intent,
               event_type="thought", payload={})
    with pytest.raises(IntegrityError), connection.begin_nested():
        insert(connection, models.TaskEvent, task_id=first, seq=2, event_type="thought", payload={})


@pytest.mark.parametrize('value',[-1,None])
def test_interrupted_count_rejects_negative_and_null(connection,value):
    _,_,task_id,_=seed_task(connection)
    with pytest.raises(IntegrityError),connection.begin_nested():
        connection.execute(sa.update(models.Task).where(models.Task.id==task_id).values(interrupted_count=value))
