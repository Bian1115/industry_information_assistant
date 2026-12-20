"""在显式 PostgreSQL 管理连接上创建、迁移和销毁本轮验收库。"""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from uuid import uuid4

from alembic import command
from alembic.config import Config
import psycopg
from psycopg import sql
from sqlalchemy.engine import URL

BACKEND = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(BACKEND))

from eval.runtime.数据库护栏 import 验收库前缀, validate_database_target, validate_sqlalchemy_target


def migrate_database(url):
    target = validate_sqlalchemy_target(url, source="Alembic 验收迁移")
    if (target.get_backend_name() != "postgresql"
            or not (target.database or "").startswith(验收库前缀)
            or target.query):
        raise ValueError("Alembic 验收迁移必须指向本步骤的临时库")
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    config.attributes["database_url"] = target.render_as_string(hide_password=False)
    command.upgrade(config, "head")


def _child_environment(info, database, directory):
    # 子进程在导入应用前拿到本轮参数，避免 libpq 继承另一套连接默认值。
    env = {key: value for key, value in os.environ.items() if not key.startswith("PG")}
    target = URL.create(
        "postgresql", username=info["user"], password=info.get("password"),
        host=info["host"], port=int(info["port"]), database=database,
    )
    env.update(
        POSTGRES_HOST=info["host"],
        POSTGRES_PORT=info["port"],
        POSTGRES_USER=info["user"],
        POSTGRES_PASSWORD=info.get("password", ""),
        POSTGRES_DB=database,
        PGHOST=info["host"],
        PGPORT=info["port"],
        PGUSER=info["user"],
        PGPASSWORD=info.get("password", ""),
        PGDATABASE=database,
        RESEARCH_CHECKPOINT_DATABASE_URL="",
        RESEARCH_SNAPSHOT_DIR=str(directory / "研究原文档案"),
        RESEARCH_ACCEPTANCE_OUTPUT_DIR=str(directory),
        DATABASE_URL=target.render_as_string(hide_password=False),
    )
    if "sslmode" in info:
        env["PGSSLMODE"] = info["sslmode"]
    # 业务 ORM 目前直接拼接这些环境变量，先验证它能正确读回账号和密码。
    orm_url = (
        f"postgresql://{env['POSTGRES_USER']}:{env['POSTGRES_PASSWORD']}"
        f"@{env['POSTGRES_HOST']}:{env['POSTGRES_PORT']}/{database}"
    )
    orm = validate_sqlalchemy_target(orm_url, source="验收子进程 ORM")
    if (orm.username, orm.password, orm.host, orm.port, orm.database) != (
        target.username, target.password or "", target.host, target.port, target.database
    ):
        raise ValueError("管理连接的账号或密码无法通过当前 ORM 环境变量安全传递")
    validate_sqlalchemy_target(target, source="验收迁移 URL")
    return env


@contextmanager
def _hold_stop_signals():
    """等待管理连接返回建库或删库结果，再响应可处理的停止信号。"""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def run_in_temporary_database(admin_conninfo, output_dir, argv, *, connect=None, run=None, workload=None):
    """迁移后把本轮环境交给子进程或工作函数，两者结束后再删库。"""
    if bool(argv) == (workload is not None):
        raise ValueError("请提供验收子进程命令或工作函数")
    # 驱动名是 SQLAlchemy 的标记，psycopg 使用 libpq URL 解析其余参数。
    admin_conninfo = re.sub(r"^postgresql\+[A-Za-z0-9_]+://", "postgresql://", admin_conninfo)
    info = validate_database_target(admin_conninfo, source="验收管理连接")
    if info.get("dbname") != "postgres" or not all(info.get(key) for key in ("host", "port", "user")):
        raise ValueError("管理连接须显式指定 postgres 库、主机、端口和账号")
    try:
        valid_port = info["port"].isdecimal() and 1 <= int(info["port"]) <= 65535
    except ValueError:
        valid_port = False
    if not valid_port or any(char in info["host"] for char in ",/:"):
        raise ValueError("管理连接须使用单个 TCP 主机和有效端口")
    if info.keys() - {"dbname", "host", "port", "user", "password", "sslmode", "connect_timeout"}:
        raise ValueError("管理连接含有无法安全转交给验收子进程的参数")
    if os.getenv("PGHOSTADDR") or os.getenv("PGSERVICE"):
        raise ValueError("验收管理连接要求清空会覆盖主机地址的 PGHOSTADDR 和 PGSERVICE")

    database = f"{验收库前缀}{uuid4().hex[:16]}"
    directory = Path(output_dir).resolve() / database
    env = _child_environment(info, database, directory)
    directory.mkdir(parents=True)
    identifier = sql.Identifier(database)
    connect = connect or psycopg.connect
    run = run or subprocess.run
    with connect(autocommit=True, **info) as admin:
        created = False
        try:
            with _hold_stop_signals():
                # 仅在明确创建成功后负责删除，避免碰撞时删除别人的数据库。
                admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(identifier))
                created = True
            run(
                [sys.executable, "-c",
                 "import os; from eval.scripts.验收临时库 import migrate_database; "
                 "migrate_database(os.environ['DATABASE_URL'])"],
                cwd=BACKEND, env=env, check=True,
            )
            if workload is not None:
                return workload(env)
            return run(argv, env=env, check=True)
        finally:
            if created:
                with _hold_stop_signals():
                    admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(identifier))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--管理连接环境变量", default="STAGE2_POSTGRES_ADMIN_URL")
    parser.add_argument("--输出目录", required=True, type=Path)
    parser.add_argument("命令", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        argv = args.命令[1:] if args.命令[:1] == ["--"] else args.命令
        return run_in_temporary_database(
            os.getenv(args.管理连接环境变量, ""), args.输出目录, argv,
        ).returncode
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    except subprocess.CalledProcessError as exc:
        return exc.returncode if exc.returncode > 0 else 128 - exc.returncode
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
