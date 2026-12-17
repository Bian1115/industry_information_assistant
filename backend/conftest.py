"""测试连接边界：默认离线；本机显式开启 PostgreSQL 时只允许隔离库。"""
import os
import socket

import pytest

# 在收集测试之前拦截网络，不让导入副作用接触数据库或模型服务。
if os.getenv("STAGE3_POSTGRES") != "1":
    os.environ.setdefault("LANGFUSE_ENABLED", "0")
    os.environ.setdefault("EVAL_TRACE_ENABLED", "0")
    def _offline_connect(*args, **kwargs):
        raise RuntimeError("离线测试禁止网络连接；请使用测试替身")
    socket.socket.connect = _offline_connect
    socket.socket.connect_ex = _offline_connect


def validate_test_database(url):
    from sqlalchemy.engine import make_url
    parsed = make_url(str(url))
    if parsed.get_backend_name() != "postgresql":
        return
    if os.getenv("STAGE3_POSTGRES") != "1":
        if os.getenv("COOKIE_ACCEPTANCE_PG") == "1" and os.getenv("DATABASE_URL"):
            from eval.runtime.数据库护栏 import 验收库前缀
            target = make_url(os.environ["DATABASE_URL"])
            if (target.get_backend_name() == "postgresql"
                    and (parsed.database or "").startswith(验收库前缀)
                    and (parsed.database, parsed.host, parsed.port, parsed.username)
                    == (target.database, target.host, target.port, target.username)):
                return
        raise RuntimeError("当前运行禁止连接 PostgreSQL")
    name = parsed.database or ""
    allowed = name == "industry_assistant_重建开发" or name.startswith(
        ("阶段2验收_", "阶段3验收_", "阶段4验收_", "流式步骤4验收_")
    )
    admin = os.getenv("STAGE2_POSTGRES_ADMIN_URL")
    if name == "postgres" and admin:
        expected = make_url(admin)
        allowed = (parsed.host, parsed.port, parsed.username) == (expected.host, expected.port, expected.username)
    if not allowed:
        raise RuntimeError("测试只允许随机验收库或 industry_assistant_重建开发，禁止主库")


from sqlalchemy import event
from sqlalchemy.engine import Engine

@event.listens_for(Engine, "engine_connect")
def _check_sqlalchemy_connection(connection):
    validate_test_database(connection.engine.url.render_as_string(hide_password=False))

# engine_connect 在底层建连之后才触发；do_connect 在任何网络动作之前再次拦截。
@event.listens_for(Engine, "do_connect")
def _before_sqlalchemy_connect(dialect, connection_record, cargs, cparams):
    if dialect.name == "postgresql":
        from sqlalchemy import URL
        validate_test_database(URL.create("postgresql", username=cparams.get("user"),
            host=cparams.get("host"), port=cparams.get("port"), database=cparams.get("dbname")))

import psycopg
_original_async_connect = psycopg.AsyncConnection.connect
_original_connect = psycopg.Connection.connect

def _check_conninfo(conninfo, kwargs):
    from psycopg.conninfo import conninfo_to_dict
    from sqlalchemy import URL
    info = conninfo_to_dict(conninfo, **kwargs)
    validate_test_database(URL.create("postgresql", username=info.get("user"),
        host=info.get("host"), port=int(info["port"]) if info.get("port") else None,
        database=info.get("dbname")))

async def _async_connect(conninfo="", **kwargs):
    _check_conninfo(conninfo, {k: v for k, v in kwargs.items() if k in {"dbname", "user", "host", "port"}})
    return await _original_async_connect(conninfo, **kwargs)

def _connect(conninfo="", **kwargs):
    _check_conninfo(conninfo, {k: v for k, v in kwargs.items() if k in {"dbname", "user", "host", "port"}})
    return _original_connect(conninfo, **kwargs)

psycopg.AsyncConnection.connect = _async_connect
psycopg.Connection.connect = _connect
psycopg.connect = _connect


@pytest.fixture(autouse=True)
def isolated_research_snapshots(tmp_path, monkeypatch):
    """离线测试把原文档案写到自己的临时目录，不接触用户已有档案。"""
    if os.getenv("STAGE3_POSTGRES") != "1":
        monkeypatch.setenv("RESEARCH_SNAPSHOT_DIR", str(tmp_path / "研究原文档案"))
