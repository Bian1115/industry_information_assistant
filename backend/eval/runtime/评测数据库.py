"""创建和迁移单轮评测库，待调用方成功导出轨迹后删除。"""

import re
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from inspect import isawaitable, iscoroutine
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.exc import DBAPIError

from eval.runtime.数据库护栏 import validate_sqlalchemy_target


_BACKEND = Path(__file__).resolve().parents[2]
_PREFIX = "industry_assistant_评测_"


def _admin_target(admin_url):
    target = validate_sqlalchemy_target(admin_url, source="评测管理连接")
    if (target.get_backend_name() != "postgresql" or target.database != "postgres"
            or not target.host or not target.username or "," in target.host
            or target.query.keys() - {"connect_timeout", "sslmode"}):
        raise ValueError("评测管理连接须显式指定单个 PostgreSQL 主机、账号和 postgres 管理库")
    return target


def _evaluation_target(admin, database_name):
    target = validate_sqlalchemy_target(admin.set(database=database_name), source="评测临时库")
    if not re.fullmatch(rf"{_PREFIX}[0-9]{{14}}", database_name or ""):
        raise ValueError("只允许操作本轮评测生成的临时数据库名")
    return target


@contextmanager
def _admin_connection(target):
    engine = create_engine(target, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as connection:
            yield connection
    finally:
        engine.dispose()


def _upgrade(target):
    config = Config(str(_BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(_BACKEND / "alembic"))
    config.attributes["database_url"] = target.render_as_string(hide_password=False)
    command.upgrade(config, "head")


def _name_collision(error):
    original = error.orig
    code = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    constraint = getattr(getattr(original, "diag", None), "constraint_name", None)
    return code == "42P04" or (code == "23505" and constraint == "pg_database_datname_index")


def create_evaluation_database(admin_url):
    """由同步评测入口调用，返回 Alembic 迁移完成的独立评测库 URL。"""
    admin = _admin_target(admin_url)
    start = datetime.now()
    with _admin_connection(admin) as connection:
        for offset in range(60):
            stamp = (start + timedelta(seconds=offset)).strftime("%Y%m%d%H%M%S")
            target = _evaluation_target(admin, _PREFIX + stamp)
            identifier = connection.dialect.identifier_preparer.quote_identifier(target.database)
            try:
                connection.exec_driver_sql(f"CREATE DATABASE {identifier} TEMPLATE template0")
            except DBAPIError as exc:
                if _name_collision(exc):
                    continue
                raise
            break
        else:
            raise RuntimeError("评测库连续 60 个时间戳重名，无法为本轮创建独立数据库")

    try:
        _upgrade(target)
    except BaseException as exc:
        try:
            drop_evaluation_database(admin, target.database)
        except Exception as cleanup_error:
            _print_retained_database(target.database, "迁移失败且自动清理失败")
            exc.add_note(f"评测库自动清理失败，错误类型 {type(cleanup_error).__name__}")
        raise
    return target


def drop_evaluation_database(admin_url, database_name):
    """用 postgres 管理连接删除指定评测库及其中全部数据。"""
    admin = _admin_target(admin_url)
    target = _evaluation_target(admin, database_name)
    with _admin_connection(admin) as connection:
        identifier = connection.dialect.identifier_preparer.quote_identifier(target.database)
        connection.exec_driver_sql(f"DROP DATABASE IF EXISTS {identifier} WITH (FORCE)")


def _print_retained_database(database_name, reason):
    print(f'{reason}，已保留评测库 {database_name}。请连接同一实例的 postgres 管理库，'
          f'在确认已导出所需文件后执行 DROP DATABASE "{database_name}" WITH (FORCE);', file=sys.stderr)


def export_and_drop_evaluation_database(admin_url, database_name, export):
    """同步导出函数接收评测库 URL，待所需运行文件全部保存成功后返回。"""
    admin = _admin_target(admin_url)
    target = _evaluation_target(admin, database_name)
    try:
        exported = export(target)
        if isawaitable(exported):
            if iscoroutine(exported):
                exported.close()
            raise TypeError("导出函数须同步等待所有文件保存完成")
    except BaseException:
        _print_retained_database(database_name, "导出失败")
        raise
    try:
        drop_evaluation_database(admin, database_name)
    except Exception:
        _print_retained_database(database_name, "导出成功但自动删库失败")
        raise
    return exported
