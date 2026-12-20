"""用连接和导出替身检查先拒绝正式库、再建库迁移、成功导出才删库。"""

import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.parse import quote

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import DBAPIError

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "app")]

from eval.runtime import 评测数据库 as lifecycle
from eval.runtime.profile import DataProfile, resolve_sql_dsn, use_profile
from eval.runtime.数据库护栏 import ProductionDatabaseError, 正式库


ADMIN = "postgresql://tester@localhost:5432/postgres"
DATABASE = "industry_assistant_评测_20261219120000"


@pytest.fixture
def operations(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2026, 12, 19, 12, 0, 0)
    monkeypatch.setattr(lifecycle, "datetime", clock)
    engine = Mock()
    connection = Mock(dialect=postgresql.dialect())
    create_engine = Mock(return_value=engine)
    upgrade = Mock()
    events = Mock()
    events.attach_mock(connection.exec_driver_sql, "sql")
    events.attach_mock(upgrade, "upgrade")

    engine.connect.return_value = nullcontext(connection)
    monkeypatch.setattr(lifecycle, "create_engine", create_engine)
    monkeypatch.setattr(lifecycle.command, "upgrade", upgrade)
    return create_engine, events


def test_formal_database_is_rejected_before_building_engine(operations, monkeypatch):
    create_engine, _ = operations
    monkeypatch.setenv("POSTGRES_DB", DATABASE)
    for target in (f"postgresql://tester@localhost/{quote(正式库)}", f"{ADMIN}?dbname={quote(正式库)}"):
        with pytest.raises(ProductionDatabaseError, match="禁止连接正式库"):
            lifecycle.create_evaluation_database(target)
    with pytest.raises(ProductionDatabaseError, match="禁止连接正式库"):
        lifecycle.drop_evaluation_database(ADMIN, 正式库)
    create_engine.assert_not_called()


@pytest.mark.asyncio
async def test_benchmark_business_target_is_rejected_before_checkpoint_pool(monkeypatch):
    from core import database
    from eval.scripts import run_deepresearch_bench as drb
    from service.deep_research_v2 import checkpointer

    monkeypatch.setattr(database, "engine", SimpleNamespace(url=f"postgresql://tester@localhost/{quote(正式库)}"))
    connect_pool = Mock()
    monkeypatch.setattr(checkpointer, "checkpointer_lifespan", connect_pool)
    with pytest.raises(ProductionDatabaseError, match="DRB 业务 ORM 禁止连接正式库"):
        async with drb.benchmark_service(1):
            pytest.fail("正式库应在进入评测服务前被拦截")
    connect_pool.assert_not_called()


def test_profile_validates_explicit_and_inherited_evaluation_connections(monkeypatch):
    monkeypatch.delenv("EVAL_PROFILE", raising=False)
    formal_url = f"postgresql://tester@localhost/{quote(正式库)}"
    assert resolve_sql_dsn(formal_url) == formal_url
    with use_profile(DataProfile("评测")):
        with pytest.raises(ProductionDatabaseError, match="禁止连接正式库"):
            resolve_sql_dsn(formal_url)
    with use_profile(DataProfile("评测", sql_dsn=formal_url)):
        with pytest.raises(ProductionDatabaseError, match="禁止连接正式库"):
            resolve_sql_dsn("sqlite://")
    with use_profile(DataProfile("评测", sql_dsn="sqlite:///题库.db")):
        assert resolve_sql_dsn(formal_url) == "sqlite:///题库.db"


def test_export_success_removes_database_after_migration_and_export(operations, tmp_path):
    _, events = operations
    target = lifecycle.create_evaluation_database(ADMIN)
    export_path = tmp_path / "运行结果.json"
    assert target.database == DATABASE
    config, revision = events.upgrade.call_args.args
    assert revision == "head"
    assert config.attributes["database_url"] == target.render_as_string(hide_password=False)

    def export(url):
        assert url == target
        export_path.write_text('{"结果": "已完成"}', encoding="utf-8")
        return export_path

    events.attach_mock(Mock(side_effect=export), "export")
    assert lifecycle.export_and_drop_evaluation_database(ADMIN, target.database, events.export) == export_path
    assert events.mock_calls == [
        call.sql(f'CREATE DATABASE "{DATABASE}" TEMPLATE template0'), call.upgrade(config, "head"),
        call.export(target), call.sql(f'DROP DATABASE IF EXISTS "{DATABASE}" WITH (FORCE)'),
    ]
    assert export_path.is_file()


def test_export_failure_retains_database_and_prints_manual_drop(operations, capsys):
    create_engine, events = operations
    target = lifecycle.create_evaluation_database(ADMIN)
    create_engine.reset_mock()
    export = Mock(side_effect=OSError("写入轨迹失败"))
    with pytest.raises(OSError, match="写入轨迹失败"):
        lifecycle.export_and_drop_evaluation_database(ADMIN, target.database, export)
    export.assert_called_once_with(target)
    create_engine.assert_not_called()
    assert events.sql.call_count == 1
    captured = capsys.readouterr().err
    assert DATABASE in captured and f'DROP DATABASE "{DATABASE}" WITH (FORCE);' in captured


def test_migration_failure_cleans_up_created_database(operations):
    _, events = operations
    events.upgrade.side_effect = RuntimeError("迁移失败")
    with pytest.raises(RuntimeError, match="迁移失败"):
        lifecycle.create_evaluation_database(ADMIN)
    assert events.sql.call_args_list == [
        call(f'CREATE DATABASE "{DATABASE}" TEMPLATE template0'),
        call(f'DROP DATABASE IF EXISTS "{DATABASE}" WITH (FORCE)'),
    ]


def test_create_collision_allocates_next_timestamp_without_touching_existing_database(operations):
    _, events = operations
    duplicate = DBAPIError("CREATE DATABASE", None, SimpleNamespace(sqlstate="42P04"))
    events.sql.side_effect = [duplicate, None]
    target = lifecycle.create_evaluation_database(ADMIN)
    assert target.database == "industry_assistant_评测_20261219120001"
    assert events.sql.call_args_list == [
        call(f'CREATE DATABASE "{DATABASE}" TEMPLATE template0'),
        call(f'CREATE DATABASE "{target.database}" TEMPLATE template0'),
    ]
