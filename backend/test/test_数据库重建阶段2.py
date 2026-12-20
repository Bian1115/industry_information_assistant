"""阶段 2 离线检查：不创建数据库、不启动应用生命周期。"""
import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "app"))
import models
from core.database import Base
from core.checkpoint_schema import prepare_checkpoint_schema
from models import Task, TaskEvent, ChatMessage

APP_TABLES = {
    "users", "chat_sessions", "chat_messages", "tasks", "task_events",
    "research_budgets", "research_budget_attempts", "research_budget_calls",
    "agent_contexts", "agent_messages", "agent_runs", "session_purges",
    "knowledge_bases", "documents", "industry_news",
    "news_collection_tasks", "policy_data", "company_data", "industry_stats", "bidding_info",
}
LANGGRAPH_TABLES = {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
MIGRATION = BACKEND / "alembic/versions/20261204_0001_目标基线.py"


def migration_module():
    spec = importlib.util.spec_from_file_location("stage2_baseline", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_registry_and_removed_fields():
    configure_mappers()
    assert set(Base.metadata.tables) == APP_TABLES
    assert len(APP_TABLES | LANGGRAPH_TABLES) == 24
    assert not hasattr(models, "ResearchRun")
    assert not hasattr(models, "AgentEvent")
    assert not hasattr(models, "MemoryJob")
    assert not {"execution_mode", "run_id", "research_status"} & set(ChatMessage.__table__.c.keys())
    assert not ChatMessage.__table__.c.turn_id.nullable
    assert "history_scope_id" not in models.AgentContext.__table__.c
    assert not {"session_id", "user_id", "query"} & set(models.AgentRun.__table__.c.keys())
    assert "last_projected_checkpoint_id" not in Task.__table__.c
    assert list(TaskEvent.__table__.primary_key.columns.keys()) == ["task_id", "seq"]


def test_all_datetime_columns_and_status_checks():
    dialect = postgresql.dialect()
    for table in Base.metadata.tables.values():
        checks = " ".join(str(c.sqltext) for c in table.constraints if isinstance(c, sa.CheckConstraint))
        for column in table.c:
            impl = column.type.dialect_impl(dialect)
            if isinstance(impl, sa.DateTime) or isinstance(getattr(impl, "impl", None), sa.DateTime):
                assert impl.timezone, f"{table.name}.{column.name}"
                assert "WITH TIME ZONE" in column.type.compile(dialect=dialect)
            if column.name == "status" or column.name.endswith("_status"):
                assert column.name in checks, f"{table.name}.{column.name}"


@pytest.mark.parametrize("table,column,target,action", [
    ("tasks", "session_id", "chat_sessions.id", "CASCADE"),
    ("tasks", "user_id", "users.id", "CASCADE"),
    ("chat_messages", "task_id", "tasks.id", "SET NULL"),
    ("task_events", "task_id", "tasks.id", "CASCADE"),
    ("research_budgets", "task_id", "tasks.id", "CASCADE"),
    ("research_budget_attempts", "task_id", "research_budgets.task_id", "CASCADE"),
    ("research_budget_calls", "attempt_id", "research_budget_attempts.attempt_id", "CASCADE"),
    ("agent_contexts", "task_id", "tasks.id", "CASCADE"),
    ("agent_messages", "task_id", "tasks.id", "CASCADE"),
    ("agent_messages", "context_id", "agent_contexts.id", "CASCADE"),
    ("agent_runs", "task_id", "tasks.id", "CASCADE"),
])
def test_declared_delete_actions(table, column, target, action):
    fk, = Base.metadata.tables[table].c[column].foreign_keys
    assert fk.target_fullname == target
    assert fk.ondelete == action
    assert not Base.metadata.tables["session_purges"].foreign_keys


class CaptureOperations:
    """收集迁移操作到内存中，用 PostgreSQL 方言编译，不打开数据库连接。"""
    def __init__(self):
        self.metadata = sa.MetaData()
        self.url = sa.make_url("postgresql+psycopg2://tester:test@localhost/阶段2离线目标")

    def create_table(self, name, *columns, **kwargs):
        return sa.Table(name, self.metadata, *columns, **kwargs)

    def create_index(self, name, table_name, columns, **kwargs):
        return sa.Index(name, *(self.metadata.tables[table_name].c[col] for col in columns), **kwargs)

    def get_context(self):
        return SimpleNamespace(as_sql=False)

    def get_bind(self):
        return SimpleNamespace(engine=SimpleNamespace(url=self.url))

    def f(self, name):
        return name


def server_default_sql(column, dialect):
    """按 PostgreSQL 实际生成的 SQL 比较默认值，如模型的 db_now() 与迁移的 clock_timestamp()。"""
    if column.server_default is None:
        return None
    arg = column.server_default.arg
    return arg if isinstance(arg, str) else str(arg.compile(dialect=dialect))


def structure(table):
    dialect = postgresql.dialect()
    return {
        "columns": [(c.name, c.type.compile(dialect=dialect), c.nullable, c.primary_key,
                     server_default_sql(c, dialect), c.comment) for c in table.c],
        "foreign_keys": sorted((f.parent.name, f.target_fullname, f.ondelete) for f in table.foreign_keys),
        "checks": sorted((c.name, str(c.sqltext)) for c in table.constraints if isinstance(c, sa.CheckConstraint)),
        "unique": sorted((c.name, tuple(c.columns.keys())) for c in table.constraints if isinstance(c, sa.UniqueConstraint)),
        "indexes": sorted(str(sa.schema.CreateIndex(i).compile(dialect=dialect)) for i in table.indexes),
    }


def test_frozen_migration_matches_models_and_passes_target_url():
    migration = migration_module()
    capture = CaptureOperations()
    setup = AsyncMock()
    with patch.object(migration, "op", capture), patch.object(migration, "prepare_checkpoint_schema", setup):
        migration.upgrade()
    # 在冻结基线的结构上继续执行后续迁移，再与最新模型逐项比较。
    script = ScriptDirectory(str(BACKEND / "alembic"))
    subsequent = list(script.walk_revisions(base=migration.revision))[:-1]
    for revision in reversed(subsequent):
        with patch.object(revision.module, "op", capture):
            revision.module.upgrade()
    assert set(capture.metadata.tables) == APP_TABLES
    for name, table in capture.metadata.tables.items():
        assert structure(table) == structure(Base.metadata.tables[name]), name
        # 编译全部建表语句，捕获未解析外键、未知类型等静态错误。
        assert "CREATE TABLE" in str(sa.schema.CreateTable(table).compile(dialect=postgresql.dialect()))
    setup.assert_awaited_once_with(capture.url.set(drivername="postgresql").render_as_string(hide_password=False))
    assert "Base.metadata" not in MIGRATION.read_text()


def test_checkpoint_setup_uses_supplied_connection():
    # 魔术方法须放在类型上；AsyncMock 自带异步上下文协议。
    manager = AsyncMock()
    saver = manager.__aenter__.return_value
    with patch("core.checkpoint_schema.AsyncPostgresSaver.from_conn_string", return_value=manager) as factory:
        asyncio.run(prepare_checkpoint_schema("postgresql://example.invalid/指定的新库"))
    factory.assert_called_once_with("postgresql://example.invalid/指定的新库")
    saver.setup.assert_awaited_once()


def test_migration_history_and_retired_schema_entrypoints():
    config = Config()
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    script = ScriptDirectory.from_config(config)
    assert script.get_heads() == ["20261218_0002"]
    assert [revision.revision for revision in script.walk_revisions()] == ["20261218_0002", "20261204_0001"]
    assert not (BACKEND / "alembic/versions_归档").exists()  # 旧迁移已删除，历史见 git
    assert not (BACKEND.parent / "docker/init-db").exists()
    assert "docker/init-db" not in (BACKEND.parent / "docker-compose.yml").read_text()
    for path in [*(BACKEND / "app").rglob("*.py"), MIGRATION]:
        source = path.read_text()
        assert "Base.metadata.create_all" not in source, str(path)
        assert "uuid_generate_v4" not in source, str(path)
        assert "uuid-ossp" not in source, str(path)
