"""受控补齐 0014 的三张预算表；不运行其他迁移、不修改版本登记。"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import importlib.util
import json
from pathlib import Path
import sys

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND / "app"))


def snapshot(connection):
    from sqlalchemy import inspect
    inspector = inspect(connection)
    result = {}
    for name in sorted(inspector.get_table_names()):
        result[name] = {
            "columns": [{**c, "type": str(c["type"].compile(dialect=connection.dialect))}
                        for c in inspector.get_columns(name)],
            "primary_key": inspector.get_pk_constraint(name),
            "foreign_keys": inspector.get_foreign_keys(name),
            "indexes": inspector.get_indexes(name),
            "unique_constraints": inspector.get_unique_constraints(name),
        }
    return result


def save(out, name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def main():
    from dotenv import load_dotenv
    load_dotenv(BACKEND / ".env")
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from sqlalchemy import create_engine, text, inspect
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from service.deep_research_v2.checkpointer import checkpoint_database_url
    from service.deep_research_v2.budget_schema import BUDGET_TABLES, inspect_budget_schema

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-database", required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    settings = conninfo_to_dict(checkpoint_database_url())
    settings["dbname"] = args.target_database
    dsn = make_conninfo(**settings)
    engine = create_engine("postgresql+psycopg://", creator=lambda: psycopg.connect(dsn, connect_timeout=5))
    result = {"日期": datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),
              "目标数据库": args.target_database, "实际提交": False, "版本登记已修改": False}
    try:
        with engine.begin() as connection:
            connection.execute(text("SET LOCAL lock_timeout = '5s'"))
            connection.execute(text("SET LOCAL statement_timeout = '60s'"))
            if args.apply:
                connection.execute(text("SELECT pg_advisory_xact_lock(hashtext('research_budget_schema_repair'))"))
            else:
                connection.execute(text("SET TRANSACTION READ ONLY"))
            before = inspect_budget_schema(connection)
            save(out, "补表前检查.json", before)
            if before["database"] != args.target_database or before["schema"] != "public":
                raise RuntimeError("目标数据库或 schema 不匹配")
            if before["revisions"] != [args.expected_revision]:
                raise RuntimeError("迁移登记与已审查版本不匹配")
            if before["tables"]:
                raise RuntimeError("目标预算表已存在或仅部分存在，拒绝跳过结构核对")
            prerequisite_errors = [e for e in before["errors"] if not e.startswith("缺少预算表 ")]
            if prerequisite_errors:
                raise RuntimeError("；".join(prerequisite_errors))
            if not connection.execute(text("SELECT has_schema_privilege(current_user, 'public', 'CREATE')")).scalar_one():
                raise RuntimeError("修复账号缺少 public 的 CREATE 权限")
            schema_before = snapshot(connection)
            save(out, "补表前结构.json", schema_before)
            counts_before = {}
            for name in schema_before:
                quoted = connection.dialect.identifier_preparer.quote(name)
                counts_before[name] = connection.execute(text(f"SELECT count(*) FROM {quoted}")).scalar_one()
            save(out, "原有表行数.json", counts_before)
            if args.apply:
                path = BACKEND / "alembic/versions/20261014_0014_研究运行预算账本.py"
                spec = importlib.util.spec_from_file_location("budget_revision_0014", path)
                migration = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(migration)
                with Operations.context(MigrationContext.configure(connection)):
                    migration.upgrade()
                after = inspect_budget_schema(connection)
                if after["errors"]:
                    raise RuntimeError("；".join(after["errors"]))
                schema_after = snapshot(connection)
                if set(schema_after) - set(schema_before) != set(BUDGET_TABLES):
                    raise RuntimeError("结构变化超出三张预算表范围")
                if {k: schema_after[k] for k in schema_before} != schema_before:
                    raise RuntimeError("原有表结构发生变化")
                for name, count in counts_before.items():
                    quoted = connection.dialect.identifier_preparer.quote(name)
                    if connection.execute(text(f"SELECT count(*) FROM {quoted}")).scalar_one() != count:
                        raise RuntimeError("原有表行数发生变化：" + name)
                if after["revisions"] != before["revisions"]:
                    raise RuntimeError("迁移登记被意外修改")
                save(out, "补表后结构.json", schema_after)
                save(out, "补表后检查.json", after)
                result.update(新增表=list(BUDGET_TABLES), 原有表结构及行数未变化=True)
        result.update(状态="已提交" if args.apply else "只读检查通过", 实际提交=args.apply)
    except Exception as exc:
        result.update(状态="失败，事务未提交", 错误类型=type(exc).__name__, 错误=str(exc))
        save(out, "执行结果.json", result)
        raise
    finally:
        engine.dispose()
    save(out, "执行结果.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
