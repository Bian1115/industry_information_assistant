"""管理步骤 6 的临时库、容器环境和应用验收窗口。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile

from dotenv import dotenv_values
from psycopg import Error as PostgresError
from sqlalchemy.engine import URL

BACKEND = Path(__file__).resolve().parents[2]
ROOT = BACKEND.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(BACKEND))

from app.scripts.容器启动 import 验收数据库主机, 验收数据库端口, validate_acceptance_database
from eval.runtime.数据库护栏 import validate_database_target
from eval.scripts.验收临时库 import run_in_temporary_database

后端 = ("backend-a", "backend-b")
应用 = ("nginx", *后端)
中间件编排 = "部署/验收中间件.yml"
应用编排 = ("部署/编排.yml", "部署/验收应用.yml")
快照路径 = "/var/lib/industry/研究原文档案"
验收Redis主机 = "step6-redis"
验收Redis端口 = "6379"
数据库核验程序 = """
import os
from app.scripts.容器启动 import validate_acceptance_database
validate_acceptance_database(os.environ)

import psycopg
from sqlalchemy import text
from core.database import engine
from service.deep_research_v2.checkpointer import checkpoint_database_url

with engine.connect() as connection:
    print(connection.execute(text("SELECT current_database()")).scalar_one())
with psycopg.connect(checkpoint_database_url()) as connection:
    print(connection.execute("SELECT current_database()").fetchone()[0])
"""
代理生命周期日志 = re.compile(
    r"signal 1 \(SIGHUP\) received.*?reconfiguring|start worker process \d+"
    r"|gracefully shutting down|worker process \d+ exited with code \d+"
)
运行日志 = re.compile(
    r"领取 task=[0-9a-f-]{36} owner=[0-9a-f-]+ token=\S+ attempt=\d+ type=(?:research|chat)"
    r"|任务已删除，正常停止 task=[0-9a-f-]{36}"
    r"|任务失去执行权，任务行仍存在 task=[0-9a-f-]{36}"
    r"|续租暂时失败，等待重试 task=[0-9a-f-]{36}"
    r"|任务执行失败 task=[0-9a-f-]{36}|任务收尾失去执行权 task=[0-9a-f-]{36}"
    r"|后台任务领取/执行失败 type=(?:research|chat)"
    r"|停机回收超时，放弃等待 \d+ 个槽位；租约将过期恢复"
    r"|定时任务调度器已(?:启动|停止)|定时任务调度器(?:启动|关闭)失败"
    r"|会话清理 数据库删除=\d+ 补清完成=\d+ 补清失败=\d+ 跳过锁=\d+ 跳过会话=\d+ 回收=\d+ 错误=\d+"
    r"|容器启动预检失败：[^\r\n]+"
    r"|Uvicorn running|Application startup complete|Shutting down|Application shutdown complete"
)


def build_backend_env(base, migrated, signing_key):
    """使用临时库脚本给出的账号和库名，指定本轮 PostgreSQL 和 Redis 的容器地址。"""
    env = {
        key: value for key, value in base.items() if value is not None
        and not key.startswith(("PG", "POSTGRES_", "STEP6_", "LANGFUSE_", "REDIS_"))
        and key != "EVAL_TRACE_LOCAL_FILE"
    }
    user, password, database = (migrated[key] for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"))
    url = URL.create("postgresql", user, password, 验收数据库主机, int(验收数据库端口), database)
    env.update(
        POSTGRES_USER=user, POSTGRES_PASSWORD=password, POSTGRES_DB=database,
        POSTGRES_HOST=验收数据库主机, POSTGRES_PORT=验收数据库端口,
        PGUSER=user, PGPASSWORD=password, PGDATABASE=database,
        PGHOST=验收数据库主机, PGPORT=验收数据库端口,
        DATABASE_URL=url.render_as_string(hide_password=False),
        RESEARCH_CHECKPOINT_DATABASE_URL="", RESEARCH_SNAPSHOT_DIR=快照路径,
        WEB_READER_CACHE_DIR="/tmp/industry-web-reader-cache",
        JWT_SECRET_KEY=signing_key, SHORT_TERM_MEMORY_ENABLED="true",
        REDIS_HOST=验收Redis主机, REDIS_PORT=验收Redis端口,
        LANGFUSE_ENABLED="0", CRAWL4AI_ENDPOINT="",
    )
    validate_acceptance_database(dict(env, STEP6_ACCEPTANCE="1", STEP6_EXPECTED_DB=database))
    return env


def write_private_env(path, env):
    # Compose 使用 raw 格式。换行无法表示为一个变量，先拒绝再创建文件。
    for key, value in env.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or any(c in value for c in "\r\n\0"):
            raise ValueError("基础环境含有非法键名或多行变量")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.writelines(f"{key}={value}\n" for key, value in sorted(env.items()))


def compose_command(project, *, apps=False):
    command = ["docker", "compose", "--env-file", "/dev/null",
               "--project-directory", str(ROOT), "-p", project, "-f", 中间件编排]
    if apps:
        for filename in 应用编排:
            command.extend(("-f", filename))
    return command


def compose(command, env, *args):
    # 完整 config、容器环境和进程 stderr 可能含凭据，调用者只提取白名单字段。
    return subprocess.run([*command, *args], cwd=ROOT, env=env, capture_output=True, text=True)


def require_compose(command, env, *args):
    result = compose(command, env, *args)
    if result.returncode:
        raise RuntimeError(f"Compose {args[0]} 执行失败（退出码 {result.returncode}）")
    return result.stdout


def verify_admin_target(project, env):
    admin = env.get("STEP6_ACCEPTANCE_ADMIN_URL", "")
    info = validate_database_target(admin, source="步骤 6 独立 PostgreSQL 管理连接")
    port = env.get("STEP6_POSTGRES_ADMIN_PORT") or "55432"
    if (not re.fullmatch(r"[1-9]\d{0,4}", port) or not 1024 <= int(port) <= 65535 or port == "5432"
            or info.keys() - {"dbname", "host", "port", "user", "password", "connect_timeout"}):
        raise ValueError("独立 PostgreSQL 必须使用 127.0.0.1 上的独立高位端口及显式连接参数")
    if (tuple(info.get(key) for key in ("host", "port", "dbname", "user"))
            != ("127.0.0.1", port, "postgres", "step6")
            or not info.get("password") or info["password"] != env.get("STEP6_POSTGRES_PASSWORD")
            or any(env.get(key) for key in ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGOPTIONS"))):
        raise ValueError("管理连接必须匹配本轮项目的回环端口、postgres 库和专用账号")
    published = require_compose(compose_command(project), env, "port", 验收数据库主机, 验收数据库端口)
    if published.strip() != f"127.0.0.1:{port}":
        raise ValueError("本轮 Compose PostgreSQL 的实际端口与管理连接不一致")
    return admin


def verify_app_config(command, env, database, env_file):
    config = json.loads(require_compose(command, env, "config", "--format", "json", "--no-env-resolution"))
    services = config["services"]
    if set(services) != {*应用, 验收数据库主机, 验收Redis主机}:
        raise ValueError("验收配置只能包含 nginx、两个后端、独立 PostgreSQL 和 Redis")
    redis = services[验收Redis主机]
    if redis.get("ports") or set(redis.get("networks", {})) != {"step6-db"}:
        raise ValueError("独立 Redis 只能接入 step6-db 网络且不得发布宿主机端口")
    for service in 后端:
        item = services[service]
        effective = item["environment"]
        files = item.get("env_file", [])
        if (item.get("ports") or len(files) != 1 or files[0].get("path") != str(env_file)
                or files[0].get("format") != "raw" or not files[0].get("required", True)
                or set(item["networks"]) != {"proxy", "industry_network", "step6-db"}
                or effective.get("STEP6_ACCEPTANCE") != "1" or effective.get("STEP6_EXPECTED_DB") != database
                or effective.get("LANGFUSE_ENABLED") != "0" or effective.get("CRAWL4AI_ENDPOINT") != ""
                or item.get("depends_on", {}).get(验收Redis主机, {}).get("condition") != "service_healthy"
                or effective.get("FORWARDED_ALLOW_IPS") != services["nginx"]["networks"]["proxy"]["ipv4_address"]
                or any(name.startswith(("PG", "POSTGRES_", "REDIS_")) or name in {
                    "DATABASE_URL", "RESEARCH_CHECKPOINT_DATABASE_URL", "SHORT_TERM_MEMORY_ENABLED"
                } for name in effective)):
            raise ValueError(f"{service} 的环境覆盖、网络或端口不符合隔离约定")


def archive_logs(command, env, directory):
    for service in 应用:
        result = compose(command, env, "logs", "--no-color", "--no-log-prefix", "--timestamps", service)
        records = []
        for line in result.stdout.splitlines():
            timestamp, _, message = line.partition(" ")
            if not re.fullmatch(r"[\dT:.+Z-]+", timestamp):
                continue
            if service == "nginx":
                try:
                    entry = json.loads(message)
                except ValueError:
                    lifecycle = 代理生命周期日志.search(message)
                    if lifecycle:
                        records.append({"time": timestamp, "message": lifecycle.group()})
                    continue
                fields = ("time", "method", "uri", "status", "seconds", "upstream", "upstream_seconds")
                if isinstance(entry, dict) and all(field in entry for field in fields):
                    records.append({field: entry[field] for field in fields})
            else:
                match = 运行日志.search(message)
                if match:
                    records.append({"time": timestamp, "message": re.sub(r" token=\S+", "", match.group())})
        (directory / f"{service}-运行摘录.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )


def run_apps(project, base, migrated):
    database = migrated["POSTGRES_DB"]
    directory = Path(migrated["RESEARCH_ACCEPTANCE_OUTPUT_DIR"])
    command = compose_command(project, apps=True)
    status_file = directory / "数据库核验.json"
    checks = {"expected": database, "backends": {}}
    private_root = ROOT / "tmp" / "步骤6验收"
    private_root.mkdir(parents=True, exist_ok=True)
    runtime_env = {key: value for key, value in os.environ.items() if key != "STEP6_ACCEPTANCE_ADMIN_URL"}
    backend_env = build_backend_env(base, migrated, secrets.token_urlsafe(48))
    with tempfile.TemporaryDirectory(prefix=f"{project}-", dir=private_root) as temporary:
        env_file = Path(temporary) / "本轮后端.env"
        write_private_env(env_file, backend_env)
        runtime_env.update(STEP6_BACKEND_ENV_FILE=str(env_file), STEP6_EXPECTED_DB=database)
        shell = Path(temporary) / "应用管理.sh"
        shell.write_text("".join(f"export {key}={shlex.quote(runtime_env[key])}\n"
                                  for key in ("STEP6_BACKEND_ENV_FILE", "STEP6_EXPECTED_DB")), encoding="utf-8")
        verify_app_config(command, runtime_env, database, env_file)
        require_compose(command, runtime_env, "config", "--quiet")
        if require_compose(command, runtime_env, "ps", "--all", "--quiet", *应用).strip():
            raise ValueError("本轮项目已有应用容器，请查明归属并选择新项目")
        try:
            require_compose(command, runtime_env, "up", "-d", "--no-build", "--wait", "--wait-timeout", "150", *应用)
            for backend in 后端:
                output = require_compose(command, runtime_env, "exec", "-T", backend, "python", "-c", 数据库核验程序)
                lines = output.splitlines()
                checks["backends"][backend] = {
                    "orm_matches": len(lines) == 2 and lines[0] == database,
                    "checkpoint_matches": len(lines) == 2 and lines[1] == database,
                }
                if not all(checks["backends"][backend].values()):
                    raise RuntimeError(f"{backend} 实际库名未通过核验")
            print(f"验收证据目录：{directory}", flush=True)
            print(f"第二个终端加载：. {shlex.quote(str(shell))}", flush=True)
            print(f"应用运维命令前缀：{shlex.join(command)}", flush=True)
            input("请先结束浏览器/压测并清理本轮共享知识库，再按回车收尾。")
        finally:
            previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
            try:
                # 停代理让订阅退出，然后让两后端在 Docker 的宽限期内归还租约。
                stop_proxy = compose(command, runtime_env, "stop", "-t", "15", "nginx")
                stop_backends = compose(command, runtime_env, "stop", "-t", "30", *后端)
                archive_logs(command, runtime_env, directory)
                checks["stop_exit_codes"] = [stop_proxy.returncode, stop_backends.returncode]
                status_file.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                # 删除本轮应用容器，避免下次 up 读取已经收回的环境文件。
                require_compose(command, runtime_env, "rm", "-f", *应用)
                if any(checks["stop_exit_codes"]):
                    raise RuntimeError("应用未全部确认停止，请核对本轮项目的运行状态")
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--基础环境", type=Path, default=ROOT / "部署" / "后端.env")
    parser.add_argument("--输出目录", type=Path, required=True)
    args = parser.parse_args()
    project = os.getenv("STEP6_COMPOSE_PROJECT", "")
    if not re.fullmatch(r"industry-step6-[a-z0-9][a-z0-9-]*", project):
        parser.error("STEP6_COMPOSE_PROJECT 必须为本轮独立项目 industry-step6-<后缀>")

    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        if not args.基础环境.is_file():
            raise ValueError("请提供显式部署基础环境文件")
        base = dotenv_values(args.基础环境, interpolate=False)
        for path in ("frontend/dist/index.html", "部署/证书/站点证书.pem", "部署/证书/站点私钥.pem"):
            if not (ROOT / path).is_file():
                raise ValueError(f"应用启动材料缺失：{path}")
        lock_dir = ROOT / "tmp" / "步骤6验收"
        lock_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_dir / f"{project}.锁", os.O_CREAT | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("本轮 Compose 项目已有验收驱动") from None
            admin = verify_admin_target(project, os.environ)
            args.输出目录.mkdir(parents=True, exist_ok=False)
            return run_in_temporary_database(
                admin, args.输出目录, [], workload=lambda migrated: run_apps(project, base, migrated),
            )
    except (ValueError, RuntimeError) as exc:
        print(f"步骤 6 验收终止：{exc}", file=sys.stderr)
        return 2
    except (PostgresError, subprocess.CalledProcessError) as exc:
        print(f"独立 PostgreSQL 管理或迁移失败（{type(exc).__name__}），请核对本轮实例和迁移输出。",
              file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
