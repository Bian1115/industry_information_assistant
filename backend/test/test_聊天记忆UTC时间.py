"""时间归一化、数据库类型和历史列迁移的离线回归。"""
import importlib.util
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from core.time_utils import UTCDateTime, as_utc, utc_now
from models.chat import ChatSession, ChatMessage

class UTCTimeTests(unittest.TestCase):
    def test_clock_and_naive_legacy_are_utc(self):
        self.assertEqual(utc_now().utcoffset(), timedelta(0))
        legacy = datetime(2026, 9, 24, 13)
        self.assertEqual(as_utc(legacy), datetime(2026, 9, 24, 13, tzinfo=timezone.utc))

    def test_offset_conversion_preserves_instant(self):
        original = datetime(2026, 9, 24, 21, tzinfo=timezone(timedelta(hours=8)))
        self.assertEqual(as_utc(original).hour, 13)
        self.assertEqual(as_utc(original).timestamp(), original.timestamp())

    def test_database_binding_and_reading_do_not_use_host_timezone(self):
        column = UTCDateTime()
        local = datetime(2026, 9, 24, 21, tzinfo=timezone(timedelta(hours=8)))
        pg_value = column.process_bind_param(local, postgresql.dialect())
        self.assertEqual(pg_value.hour, 13)
        self.assertEqual(pg_value.utcoffset(), timedelta(0))
        sqlite_value = column.process_bind_param(local, sqlite.dialect())
        self.assertEqual(sqlite_value, datetime(2026, 9, 24, 13))
        self.assertEqual(column.process_result_value(sqlite_value, sqlite.dialect()), pg_value)
        self.assertEqual(column.process_result_value(local, postgresql.dialect()), pg_value)
        self.assertIsNone(column.process_bind_param(None, postgresql.dialect()))
        self.assertIsNone(column.process_result_value(None, postgresql.dialect()))

    def test_model_time_columns_declare_timestamptz(self):
        for model in (ChatSession, ChatMessage):
            for column in model.__table__.columns:
                if isinstance(column.type, UTCDateTime):
                    with self.subTest(table=model.__tablename__, column=column.name):
                        self.assertEqual(column.type.compile(dialect=postgresql.dialect()), 'TIMESTAMP WITH TIME ZONE')
                        if column.default is not None:
                            self.assertEqual(column.default.arg(None).utcoffset(), timedelta(0))


if __name__ == '__main__':
    unittest.main()
