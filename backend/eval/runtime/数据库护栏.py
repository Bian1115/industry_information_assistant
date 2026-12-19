"""在评估入口解析待连接的 PostgreSQL 目标，拒绝正式库。"""

import os
from pathlib import Path
from urllib.parse import unquote

from dotenv import dotenv_values
from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

# 评测进程可以覆盖 POSTGRES_DB 来使用临时库，正式库名仍取项目 .env。
_env_file = Path(__file__).resolve().parents[2] / ".env"
正式库 = dotenv_values(_env_file, interpolate=False).get("POSTGRES_DB") or "industry_assistant_新"
验收库前缀 = "流式步骤4验收_"


class ProductionDatabaseError(ValueError):
    """正式库必须终止评估，即使原计划只查可选统计。"""


def _reject_production(name, source):
    if name == 正式库:
        raise ProductionDatabaseError(f"{source} 禁止连接正式库 {正式库}")


def validate_database_target(conninfo="", *, source, **connect_params):
    """解析 libpq URL 或键值连接串，按驱动语义应用显式参数覆盖。"""
    try:
        info = conninfo_to_dict(conninfo, **connect_params)
    except ProgrammingError:
        raise ValueError(f"{source} 的 PostgreSQL 连接参数无法解析") from None
    name = info.get("dbname")
    if not name:
        if info.get("service") or os.getenv("PGSERVICE"):
            raise ValueError(f"{source} 必须给出显式数据库名，无法校验服务别名的目标")
        name = os.getenv("PGDATABASE") or info.get("user") or os.getenv("PGUSER") or os.getenv("USER")
    _reject_production(name, source)
    if not name:
        raise ValueError(f"{source} 无法确定待连接的数据库名")
    return info


def validate_sqlalchemy_target(target, *, source):
    """检查 ORM URL 和驱动将实际传给 libpq 的参数。"""
    try:
        url = make_url(target)
    except ArgumentError:
        raise ValueError(f"{source} 的数据库 URL 无法解析") from None
    if url.get_backend_name() != "postgresql":
        return url
    _reject_production(unquote(url.database or ""), source)
    args, params = url.get_dialect()().create_connect_args(url)
    validate_database_target(*(args or [""]), source=source, **params)
    return url
