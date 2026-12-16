import stat
from unittest.mock import Mock

import pytest

from app.scripts import 容器启动
from eval.runtime.数据库护栏 import ProductionDatabaseError, 正式库
from eval.scripts import 步骤6联调驱动 as 驱动


@pytest.fixture
def env():
    return {
        "STEP6_ACCEPTANCE": "1",
        "STEP6_EXPECTED_DB": "流式步骤4验收_0123456789abcdef",
        "POSTGRES_DB": "流式步骤4验收_0123456789abcdef",
        "POSTGRES_HOST": "step6-postgres",
        "POSTGRES_PORT": "5432",
        "POSTGRES_USER": "step6",
        "POSTGRES_PASSWORD": "offline-test-password",
        "FORWARDED_ALLOW_IPS": "172.29.46.10",
    }


@pytest.mark.parametrize("key", ["POSTGRES_DB", "STEP6_EXPECTED_DB"])
def test_拒绝正式库(env, key):
    env[key] = 正式库
    with pytest.raises(ProductionDatabaseError, match="禁止连接正式库"):
        容器启动.validate_acceptance_database(env)


def test_拒绝另一轮库名(env):
    env["POSTGRES_DB"] = "流式步骤4验收_fedcba9876543210"
    with pytest.raises(ValueError, match="本轮创建"):
        容器启动.validate_acceptance_database(env)


@pytest.mark.parametrize(("key", "value", "message"), [
    ("RESEARCH_CHECKPOINT_DATABASE_URL", "postgresql://step6@step6-postgres:5432/other", "检查点"),
    ("RESEARCH_CHECKPOINT_DATABASE_URL", "host=step6-postgres port=5432 dbname=industry_assistant_新", "正式库"),
    ("RESEARCH_CHECKPOINT_DATABASE_URL", "host=step6-postgres port=5432 dbname={db} service=other", "检查点"),
    ("DATABASE_URL", "postgresql://step6@step6-postgres:5432/other", "DATABASE_URL"),
    ("DATABASE_URL", "postgresql://step6@step6-postgres:5432/{db}?hostaddr=127.0.0.1", "DATABASE_URL"),
    ("DATABASE_URL", "sqlite:///dummy", "DATABASE_URL"),
    ("DATABASE_URL", "", "DATABASE_URL"),
    ("PGHOST", "postgres", "PGHOST"),
    ("PGPORT", "55432", "PGPORT"),
    ("PGDATABASE", 正式库, "PGDATABASE"),
    ("PGUSER", "postgres", "PGUSER"),
    ("PGHOSTADDR", "127.0.0.1", "PGHOSTADDR"),
    ("PGSERVICE", "other", "PGSERVICE"),
    ("PGSERVICEFILE", "/tmp/other", "PGSERVICEFILE"),
    ("PGOPTIONS", "-c search_path=other", "PGOPTIONS"),
    ("POSTGRES_HOST", "postgres", "独立 PostgreSQL"),
    ("POSTGRES_PORT", "55432", "独立 PostgreSQL"),
    ("POSTGRES_PASSWORD", "dummy@other", "业务 ORM"),
    ("STEP6_ACCEPTANCE", "0", "配置不一致"),
])
def test_拒绝连接改向(env, key, value, message):
    env[key] = value.format(db=env["POSTGRES_DB"])
    with pytest.raises(ValueError, match=message):
        容器启动.validate_acceptance_database(env)


@pytest.mark.parametrize("key", [
    "STEP6_EXPECTED_DB", "POSTGRES_DB", "POSTGRES_HOST", "POSTGRES_PORT",
    "POSTGRES_USER", "POSTGRES_PASSWORD",
])
def test_拒绝缺少变量(env, key):
    del env[key]
    with pytest.raises(ValueError, match=key):
        容器启动.validate_acceptance_database(env)


@pytest.mark.parametrize("mode", [{}, {"STEP6_ACCEPTANCE": "0"}])
def test_非验收模式不要求验收库(mode):
    command = 容器启动.uvicorn_command(dict(mode, POSTGRES_DB="app", FORWARDED_ALLOW_IPS="172.29.46.10"))
    assert command[command.index("--workers") + 1] == "1"
    assert command[command.index("--timeout-graceful-shutdown") + 1] == "5"
    assert command[command.index("--forwarded-allow-ips") + 1] == "172.29.46.10"


def test_可验证的显式检查点被接受(env):
    env["RESEARCH_CHECKPOINT_DATABASE_URL"] = (
        f"postgresql://step6@step6-postgres:5432/{env['POSTGRES_DB']}"
    )
    env["DATABASE_URL"] = env["RESEARCH_CHECKPOINT_DATABASE_URL"]
    容器启动.validate_acceptance_database(env)


def test_启动程序预检失败时不启动应用(env, monkeypatch, capsys):
    monkeypatch.setattr(容器启动.os, "environ", dict(env, POSTGRES_DB=正式库))
    execvp = Mock()
    monkeypatch.setattr(容器启动.os, "execvp", execvp)
    assert 容器启动.main() == 2
    execvp.assert_not_called()
    assert "禁止连接正式库" in capsys.readouterr().err


@pytest.mark.parametrize("ip", ["", "*", "172.29.46.0/24", "172.29.46.10,172.29.46.11"])
def test_只信任单个代理地址(env, ip):
    with pytest.raises(ValueError, match="FORWARDED_ALLOW_IPS"):
        容器启动.uvicorn_command(dict(env, FORWARDED_ALLOW_IPS=ip))


def test_验收环境覆盖数据库和本机服务(env, tmp_path):
    base = {
        "POSTGRES_DB": 正式库, "DATABASE_URL": "old", "PGSERVICE": "old",
        "PGHOSTADDR": "192.0.2.1", "RESEARCH_CHECKPOINT_DATABASE_URL": "old",
        "LANGFUSE_ENABLED": "1", "LANGFUSE_BASE_URL": "old",
        "CRAWL4AI_ENDPOINT": "old", "JWT_SECRET_KEY": "old",
        "REDIS_HOST": "redis", "REDIS_PORT": "6380", "REDIS_PASSWORD": "old",
        "REDIS_DB": "9", "SHORT_TERM_MEMORY_ENABLED": "0",
        "EVAL_TRACE_LOCAL_FILE": "/old", "TEST_SETTINGS": '$raw"literal',
    }
    generated = 驱动.build_backend_env(base, env, "fresh-signing-key")
    assert generated["POSTGRES_HOST"] == generated["PGHOST"] == "step6-postgres"
    assert generated["POSTGRES_DB"] == generated["PGDATABASE"] == env["POSTGRES_DB"]
    assert generated["RESEARCH_CHECKPOINT_DATABASE_URL"] == ""
    assert generated["CRAWL4AI_ENDPOINT"] == ""
    assert generated["LANGFUSE_ENABLED"] == "0"
    assert generated["SHORT_TERM_MEMORY_ENABLED"] == "true"
    assert generated["REDIS_HOST"] == "step6-redis"
    assert generated["REDIS_PORT"] == "6379"
    assert generated["JWT_SECRET_KEY"] == "fresh-signing-key"
    assert not generated.keys() & {"PGSERVICE", "PGHOSTADDR", "LANGFUSE_BASE_URL",
                                   "EVAL_TRACE_LOCAL_FILE", "REDIS_PASSWORD", "REDIS_DB"}
    path = tmp_path / "验收.env"
    驱动.write_private_env(path, generated)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    contents = path.read_text()
    assert 'TEST_SETTINGS=$raw"literal\n' in contents
    assert "REDIS_HOST=step6-redis\n" in contents
    assert "REDIS_PORT=6379\n" in contents
    assert "SHORT_TERM_MEMORY_ENABLED=true\n" in contents
    with pytest.raises(FileExistsError):
        驱动.write_private_env(path, generated)


def test_管理端口必须属于本轮项目(monkeypatch):
    env = {
        "STEP6_POSTGRES_ADMIN_PORT": "55432",
        "STEP6_POSTGRES_PASSWORD": "offline",
        "STEP6_ACCEPTANCE_ADMIN_URL": "postgresql://step6:offline@127.0.0.1:55432/postgres",
    }
    call = Mock(return_value="127.0.0.1:55432\n")
    monkeypatch.setattr(驱动, "require_compose", call)
    assert 驱动.verify_admin_target("industry-step6-offline", env) == env["STEP6_ACCEPTANCE_ADMIN_URL"]
    assert call.call_args.args[2:] == ("port", "step6-postgres", "5432")
    call.return_value = "127.0.0.1:5432\n"
    with pytest.raises(ValueError, match="实际端口"):
        驱动.verify_admin_target("industry-step6-offline", env)
