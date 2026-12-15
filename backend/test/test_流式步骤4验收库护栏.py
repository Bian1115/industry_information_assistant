"""使用假连接和假子进程验证建连前护栏及临时库生命周期。"""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import quote

import pytest
from sqlalchemy.engine import make_url

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "app")]

from eval.runtime.数据库护栏 import 验收库前缀, validate_database_target, validate_sqlalchemy_target
from eval.scripts import 验收临时库 as temporary


FORMAL = "industry_assistant_新"
ADMIN = "postgresql://验收者:pass%2Bword@localhost:5432/postgres"


@pytest.mark.parametrize("target", [
    f"postgresql://localhost:5432/{FORMAL}",
    f"postgresql://localhost:5432/{quote(FORMAL)}",
    f"postgresql://localhost:5432/postgres?dbname={quote(FORMAL)}",
    f"postgresql+psycopg://localhost:5432/{quote(FORMAL)}",
    f"postgresql+psycopg://localhost:5432/postgres?dbname={quote(FORMAL)}",
    f"host=localhost port=5432 dbname='{FORMAL}' user=验收者",
])
def test_production_rejection_occurs_before_management_connection(target, tmp_path):
    factory = Mock()
    with pytest.raises(ValueError, match=FORMAL):
        temporary.run_in_temporary_database(target, tmp_path, ["worker"], connect=factory)
    factory.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("url", [
    f"postgresql+psycopg2://localhost:5432/{quote(FORMAL)}",
    f"postgresql://localhost:5432/sample?dbname={quote(FORMAL)}",
])
def test_sqlalchemy_url_encoding_and_libpq_query_override(url):
    with pytest.raises(ValueError, match=FORMAL):
        validate_sqlalchemy_target(url, source="ORM")
    assert validate_sqlalchemy_target(
        "postgresql://localhost:5432/industry_assistant", source="ORM"
    ).database == "industry_assistant"


def test_explicit_keyword_and_environment_targets_use_libpq_precedence(monkeypatch):
    monkeypatch.setenv("PGDATABASE", FORMAL)
    with pytest.raises(ValueError, match=FORMAL):
        validate_database_target("host=localhost user=验收", source="测试")
    with pytest.raises(ValueError, match=FORMAL):
        validate_database_target("dbname=postgres", dbname=FORMAL, source="测试")
    info = validate_database_target("host=localhost user=验收", dbname="postgres", source="测试")
    assert info["dbname"] == "postgres"


@pytest.mark.parametrize("target", ["", "dbname=postgres user=验收", "postgresql://user@localhost:5432/other"])
def test_management_connection_requires_explicit_parameters(target, tmp_path):
    factory = Mock()
    with pytest.raises(ValueError):
        temporary.run_in_temporary_database(target, tmp_path, ["worker"], connect=factory)
    factory.assert_not_called()


class FakeAdmin:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        self.log.append("管理连接已打开")
        return self

    def __exit__(self, *_):
        self.log.append("管理连接已关闭")

    def execute(self, statement):
        self.log.append(statement.as_string())


@pytest.mark.parametrize("scheme", ["postgresql", "postgresql+psycopg", "postgresql+psycopg2"])
def test_management_url_from_environment_accepts_both_schemes(scheme, tmp_path, monkeypatch):
    target = ADMIN.replace("postgresql", scheme, 1) + "?sslmode=require&connect_timeout=3"
    monkeypatch.setenv("STAGE2_POSTGRES_ADMIN_URL", target)
    monkeypatch.setattr(sys, "argv", ["验收临时库.py", "--输出目录", str(tmp_path), "--", "worker"])
    log = []
    connect = Mock(return_value=FakeAdmin(log))
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(temporary.psycopg, "connect", connect)
    monkeypatch.setattr(temporary.subprocess, "run", run)

    assert temporary.main() == 0
    connect.assert_called_once_with(autocommit=True, dbname="postgres", host="localhost", port="5432",
                                    user="验收者", password="pass+word", sslmode="require", connect_timeout="3")
    env = run.call_args.kwargs["env"]
    assert env["PGSSLMODE"] == "require"
    assert env["POSTGRES_DB"].startswith(验收库前缀)
    assert log[1].startswith("CREATE DATABASE ") and log[-2].startswith("DROP DATABASE ")


@pytest.mark.parametrize("failure", [None, "migration", "worker", "interruption"])
def test_child_env_and_cleanup_even_when_migration_or_worker_fails(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("POSTGRES_DB", FORMAL)
    monkeypatch.setenv("DATABASE_URL", f"postgresql://localhost/{FORMAL}")
    monkeypatch.setenv("RESEARCH_CHECKPOINT_DATABASE_URL", f"postgresql://localhost/{FORMAL}")
    monkeypatch.setenv("PGDATABASE", FORMAL)
    monkeypatch.setenv("PGHOST", "旧主机")
    monkeypatch.setenv("RESEARCH_SNAPSHOT_DIR", "/旧目录")
    log, child_envs = [], []
    connect = Mock(return_value=FakeAdmin(log))

    def run(argv, *, env, check, cwd=None):
        kind = "migration" if cwd is not None else "worker"
        assert check
        if kind == "migration":
            assert "migrate_database(os.environ['DATABASE_URL'])" in argv[-1]
        else:
            assert argv == ["worker", "--离线"]
        child_envs.append(env.copy())
        log.append(kind)
        if failure == "interruption" and kind == "worker":
            raise KeyboardInterrupt
        if failure == kind:
            raise subprocess.CalledProcessError(2, argv)
        return SimpleNamespace(returncode=0)

    def invoke():
        return temporary.run_in_temporary_database(ADMIN, tmp_path, ["worker", "--离线"],
                                                   connect=connect, run=run)

    if failure:
        with pytest.raises(KeyboardInterrupt if failure == "interruption" else subprocess.CalledProcessError):
            invoke()
    else:
        assert invoke().returncode == 0
    connect.assert_called_once_with(autocommit=True, dbname="postgres", host="localhost", port="5432",
                                    user="验收者", password="pass+word")
    steps = ["migration"] if failure == "migration" else ["migration", "worker"]
    name = child_envs[0]["POSTGRES_DB"]
    assert name.startswith(验收库前缀)
    assert log == [
        "管理连接已打开", f'CREATE DATABASE "{name}" TEMPLATE template0', *steps,
        f'DROP DATABASE "{name}" WITH (FORCE)', "管理连接已关闭",
    ]
    for env in child_envs:
        assert env["POSTGRES_DB"] == env["PGDATABASE"] == name
        parsed = make_url(env["DATABASE_URL"])
        assert parsed.database == name
        assert parsed.password == "pass+word"
        assert env["RESEARCH_CHECKPOINT_DATABASE_URL"] == ""
        assert env["PGHOST"] == "localhost"
        assert Path(env["RESEARCH_ACCEPTANCE_OUTPUT_DIR"]) == tmp_path.resolve() / name
        assert Path(env["RESEARCH_SNAPSHOT_DIR"]) == tmp_path.resolve() / name / "研究原文档案"


def test_failed_create_does_not_drop_a_database_the_run_did_not_create(tmp_path):
    admin = FakeAdmin([])
    admin.execute = Mock(side_effect=RuntimeError("模拟重名"))
    start = Mock()
    with pytest.raises(RuntimeError, match="重名"):
        temporary.run_in_temporary_database(ADMIN, tmp_path, ["worker"],
                                            connect=Mock(return_value=admin), run=start)
    admin.execute.assert_called_once()
    assert admin.execute.call_args.args[0].as_string().startswith("CREATE DATABASE ")
    start.assert_not_called()


def test_migration_passes_explicit_url_to_alembic_and_rejects_formal_override(monkeypatch):
    monkeypatch.setenv("POSTGRES_DB", FORMAL)
    upgrade = Mock()
    monkeypatch.setattr(temporary.command, "upgrade", upgrade)
    target = f"postgresql://user:abc%25def@localhost:5432/{验收库前缀}1234"
    temporary.migrate_database(target)
    config, revision = upgrade.call_args.args
    assert config.attributes["database_url"] == target
    assert revision == "head"
    with pytest.raises(ValueError, match=FORMAL):
        temporary.migrate_database(f"{target}?dbname={quote(FORMAL)}")
    with pytest.raises(ValueError, match="临时库"):
        temporary.migrate_database(f"{target}?dbname=other")
    upgrade.assert_called_once()


@pytest.mark.asyncio
async def test_benchmark_explicit_checkpoint_target_is_rejected_before_pool(monkeypatch):
    from core import database
    from eval.scripts import run_deepresearch_bench as drb
    from service.deep_research_v2 import checkpointer

    safe = make_url("postgresql://user@localhost/database")
    monkeypatch.setattr(database, "engine", SimpleNamespace(url=safe))
    monkeypatch.setenv("POSTGRES_DB", "database")
    monkeypatch.setenv("RESEARCH_CHECKPOINT_DATABASE_URL", f"postgresql://localhost/{quote(FORMAL)}")
    pool = AsyncMock()
    monkeypatch.setattr(checkpointer, "checkpointer_lifespan", pool)
    with pytest.raises(ValueError, match=FORMAL):
        async with drb.benchmark_service(1):
            pytest.fail("不得打开连接池")
    pool.assert_not_called()


def test_benchmark_trace_query_rejects_production_before_session(monkeypatch):
    from core import database
    from eval.scripts import run_deepresearch_bench as drb

    url = make_url(f"postgresql://localhost/{FORMAL}")
    session = Mock(kw={"bind": SimpleNamespace(url=url)})
    monkeypatch.setattr(database, "SessionLocal", session)
    with pytest.raises(ValueError, match=FORMAL):
        drb._fetch_trace_stats("测试")
    monkeypatch.setattr(drb, "show_stat", Mock())
    monkeypatch.setattr(drb, "write_report", lambda model, stamp: drb._fetch_trace_stats(model))
    monkeypatch.setattr(sys, "argv", ["DRB", "--stat", "--model-name", "测试"])
    with pytest.raises(ValueError, match=FORMAL):
        drb.main()
    session.assert_not_called()
