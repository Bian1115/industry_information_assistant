"""预算缺表时关闭连接池，阻止研究入口开放；不连接真实数据库。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
from service.deep_research_v2 import checkpointer, budget_schema


class TypeIdentity(unittest.TestCase):
    def test_postgres_float_alias_is_equal_but_real_is_different(self):
        from sqlalchemy import Float
        from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, REAL, dialect
        signature = lambda value: budget_schema.type_signature(value, dialect())
        self.assertEqual(signature(Float()), signature(DOUBLE_PRECISION()))
        self.assertNotEqual(signature(Float()), signature(REAL()))


class StartupReadiness(unittest.IsolatedAsyncioTestCase):
    async def test_missing_schema_closes_pool_and_never_opens_service(self):
        pool = SimpleNamespace(open=AsyncMock(), wait=AsyncMock(), close=AsyncMock())
        app = SimpleNamespace(state=SimpleNamespace())
        with patch.object(checkpointer, "build_pool", return_value=pool), patch.object(
            budget_schema, "require_budget_schema", side_effect=budget_schema.ResearchSchemaNotReady("缺少预算表")
        ):
            with self.assertRaisesRegex(budget_schema.ResearchSchemaNotReady, "缺少预算表"):
                async with checkpointer.checkpointer_lifespan(app, "测试连接"):
                    self.fail("缺表时不得开放研究服务")
        pool.close.assert_awaited_once()
        self.assertIsNone(app.state.research_checkpointer)

    async def test_valid_tables_with_old_revision_reports_review_without_stamping(self):
        pool = SimpleNamespace(open=AsyncMock(), wait=AsyncMock(), close=AsyncMock())
        app = SimpleNamespace(state=SimpleNamespace())
        report = {"migration_review_required": True, "revisions": ["20260919_0008"], "errors": []}
        saver = object()
        with patch.object(checkpointer, "build_pool", return_value=pool), patch.object(
            checkpointer, "LeaseFencedPostgresSaver", return_value=saver
        ), patch.object(budget_schema, "require_budget_schema", return_value=report) as check:
            async with checkpointer.checkpointer_lifespan(app, "测试连接") as actual:
                self.assertIs(actual, saver)
                self.assertEqual(app.state.research_schema_readiness, report)
            check.assert_called_once_with("测试连接")
        pool.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
