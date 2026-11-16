"""部署与启动共用的预算结构只读检查；检查过程不创建或修复数据库。"""
from __future__ import annotations

import psycopg
from sqlalchemy import create_engine, inspect, text

from models.research_budget import ResearchBudget, ResearchBudgetAttempt, ResearchBudgetCall

BUDGET_MODELS = (ResearchBudget, ResearchBudgetAttempt, ResearchBudgetCall)
BUDGET_TABLES = tuple(model.__tablename__ for model in BUDGET_MODELS)
BUDGET_REVISION = "20261014_0014"


def type_signature(column_type, dialect):
    value = str(column_type.compile(dialect=dialect))
    # PostgreSQL 中不带精度的 FLOAT 是 DOUBLE PRECISION；反射后使用后者名称。
    return "DOUBLE PRECISION" if value == "FLOAT" else value


class ResearchSchemaNotReady(RuntimeError):
    """研究依赖的表尚未部署；调用方应阻止研究服务开放。"""


def inspect_budget_schema(connection):
    """从给定连接读取实际结构，与当前预算模型逐项比较。"""
    inspector = inspect(connection)
    identity = dict(connection.execute(text(
        "SELECT current_database() AS database, current_schema() AS schema"
    )).mappings().one())
    errors = []
    if not inspector.has_table("research_runs"):
        errors.append("缺少前置表 research_runs")
    else:
        columns = {c["name"]: c for c in inspector.get_columns("research_runs")}
        if inspector.get_pk_constraint("research_runs")["constrained_columns"] != ["run_id"]:
            errors.append("research_runs.run_id 必须是主键")
        if "run_id" not in columns or str(columns["run_id"]["type"]) != "VARCHAR(64)":
            errors.append("research_runs.run_id 必须为 VARCHAR(64)")
    present = []
    for model in BUDGET_MODELS:
        table = model.__table__
        if not inspector.has_table(table.name):
            errors.append(f"缺少预算表 {table.name}")
            continue
        present.append(table.name)
        actual = {c["name"]: c for c in inspector.get_columns(table.name)}
        if set(actual) != set(table.columns.keys()):
            errors.append(f"{table.name} 字段集合不匹配")
        for column in table.columns:
            found = actual.get(column.name)
            if found is None:
                continue
            wanted_type = type_signature(column.type, connection.dialect)
            actual_type = type_signature(found["type"], connection.dialect)
            if wanted_type != actual_type or column.nullable != found["nullable"]:
                errors.append(f"{table.name}.{column.name} 类型或非空约束不匹配")
        if inspector.get_pk_constraint(table.name)["constrained_columns"] != [c.name for c in table.primary_key]:
            errors.append(f"{table.name} 主键不匹配")
        foreign_keys = inspector.get_foreign_keys(table.name)
        for constraint in table.foreign_key_constraints:
            element = next(iter(constraint.elements))
            if not any(
                f["constrained_columns"] == [element.parent.name]
                and f["referred_table"] == element.column.table.name
                and f["referred_columns"] == [element.column.name]
                and f.get("referred_schema") in (None, identity["schema"])
                and f.get("options", {}).get("ondelete") == constraint.ondelete
                for f in foreign_keys
            ):
                errors.append(f"{table.name} 外键或级联规则不匹配")
        indexes = inspector.get_indexes(table.name)
        for index in table.indexes:
            if not any(i["name"] == index.name and i["column_names"] == [c.name for c in index.columns]
                       and bool(i["unique"]) == bool(index.unique) for i in indexes):
                errors.append(f"缺少或不匹配的索引 {index.name}")
        for privilege in ("SELECT", "INSERT", "UPDATE"):
            granted = connection.execute(text(
                "SELECT has_table_privilege(current_user, :name, :privilege)"
            ), {"name": table.name, "privilege": privilege}).scalar_one()
            if not granted:
                errors.append(f"当前研究账号缺少 {table.name} 的 {privilege} 权限")
    revisions = (list(connection.execute(text("SELECT version_num FROM alembic_version")).scalars())
                 if inspector.has_table("alembic_version") else [])
    return {**identity, "tables": present, "errors": errors, "revisions": revisions,
            "migration_review_required": revisions != [BUDGET_REVISION]}


def require_budget_schema(database_url):
    """使用研究连接账号只读检查；连接串不出现在检查报告或异常文本中。"""
    engine = create_engine("postgresql+psycopg://", creator=lambda: psycopg.connect(database_url, connect_timeout=5))
    try:
        with engine.begin() as connection:
            connection.execute(text("SET TRANSACTION READ ONLY"))
            result = inspect_budget_schema(connection)
        if result["errors"]:
            raise ResearchSchemaNotReady(
                "研究数据库结构未就绪：" + "；".join(result["errors"])
                + "。请完成研究预算表部署后重新启动；应用不会自动建表。"
            )
        return result
    finally:
        engine.dispose()
