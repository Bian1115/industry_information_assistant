"""在导入完整应用前校验容器的验收数据库和代理信任配置。"""

import ipaddress
import os
import re
import sys

from sqlalchemy.exc import SQLAlchemyError

from eval.runtime.数据库护栏 import (
    ProductionDatabaseError,
    validate_database_target,
    validate_sqlalchemy_target,
    验收库前缀,
)

验收数据库主机 = "step6-postgres"
验收数据库端口 = "5432"


def _validate_url(value, target, source):
    try:
        url = validate_sqlalchemy_target(value, source=source)
        endpoint = (url.host, str(url.port if url.port is not None else 5432), url.database)
    except ProductionDatabaseError:
        raise
    except (TypeError, ValueError, SQLAlchemyError, ImportError):
        raise ValueError(f"{source} 的连接目标无法校验") from None
    if url.get_backend_name() != "postgresql" or endpoint != target or url.query:
        raise ValueError(f"{source} 必须显式指向本轮数据库，且不得带连接覆盖参数")
    return url


def validate_acceptance_database(env):
    """仅解析环境变量和连接串，预检本身不建立连接。"""
    mode = env.get("STEP6_ACCEPTANCE", "")
    expected = env.get("STEP6_EXPECTED_DB", "")
    if mode in ("", "0") and not expected:
        return
    if mode != "1":
        raise ValueError("STEP6_ACCEPTANCE 与 STEP6_EXPECTED_DB 配置不一致")
    required = (
        "STEP6_EXPECTED_DB", "POSTGRES_HOST", "POSTGRES_PORT",
        "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD",
    )
    for key in required:
        if not env.get(key, "").strip():
            raise ValueError(f"验收模式缺少 {key}")

    host, port, database, user, password = (env[key] for key in required[1:])
    validate_database_target(source="验收业务库", dbname=database)
    validate_database_target(source="验收预期库", dbname=expected)
    if not re.fullmatch(re.escape(验收库前缀) + r"[0-9a-f]{16}", expected) or database != expected:
        raise ValueError("POSTGRES_DB 必须等于临时库脚本为本轮创建的库名")
    if (host, port) != (验收数据库主机, 验收数据库端口):
        raise ValueError("验收后端必须连接独立 PostgreSQL 的容器地址")

    defaults = dict(PGHOST=host, PGPORT=port, PGDATABASE=database, PGUSER=user, PGPASSWORD=password)
    for key, value in defaults.items():
        if key in env and env[key] != value:
            raise ValueError(f"{key} 与本轮验收连接不一致")
    for key in ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGOPTIONS"):
        if env.get(key):
            raise ValueError(f"验收模式必须清除 {key}")

    target = (host, port, database)
    # 与 core.database 相同的拼接方式，检查账号密码能否被 ORM 原样解析。
    orm = _validate_url(f"postgresql://{user}:{password}@{host}:{port}/{database}", target, "业务 ORM")
    if (orm.username, orm.password) != (user, password):
        raise ValueError("业务 ORM 无法原样解析本轮 PostgreSQL 账号或密码")

    # 空值让应用从已验证的 POSTGRES_* 派生检查点连接。
    checkpoint = env.get("RESEARCH_CHECKPOINT_DATABASE_URL", "").strip()
    if checkpoint:
        info = validate_database_target(checkpoint, source="研究检查点")
        if (tuple(info.get(key) for key in ("host", "port", "dbname")) != target
                or info.keys() - {"host", "port", "dbname", "user", "password", "connect_timeout"}):
            raise ValueError("研究检查点必须显式指向本轮数据库，且不得带连接覆盖参数")
    if "DATABASE_URL" in env:
        _validate_url(env["DATABASE_URL"], target, "DATABASE_URL")


def uvicorn_command(env):
    validate_acceptance_database(env)
    allowed_ip = env.get("FORWARDED_ALLOW_IPS", "")
    try:
        if "%" in allowed_ip:
            raise ValueError
        ipaddress.ip_address(allowed_ip)
    except ValueError:
        raise ValueError("FORWARDED_ALLOW_IPS 必须是 nginx 的单个 IP 地址") from None

    return [
        "uvicorn", "app_main:app", "--host", "0.0.0.0", "--port", "8000",
        "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", allowed_ip,
        "--timeout-graceful-shutdown", "5",
    ]


def main():
    try:
        command = uvicorn_command(os.environ)
    except ValueError as exc:
        print(f"容器启动预检失败：{exc}", file=sys.stderr)
        return 2
    os.execvp(command[0], command)


if __name__ == "__main__":
    raise SystemExit(main())
