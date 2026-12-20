"""会话 TTL 的边界、消息续期、访问控制与调度离线回归；清理集成见阶段5真实迁移用例。"""

import asyncio
import sys
import unittest
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from sqlalchemy import JSON, MetaData, create_engine, event
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import sessionmaker

from core.time_utils import session_expiry_time, utc_now
from models.chat import ChatMessage, ChatSession
from models.user import User
from models.task import Task
from service.conversation_service import ConversationNotFoundError, ConversationService
from service.session_memory_service import RedisSessionMemoryService

MODELS = (User, ChatSession, ChatMessage, Task)


class SessionExpiryTests(unittest.TestCase):
    def setUp(self):
        self.now = utc_now()
        self.engine = self.create_engine()
        metadata = MetaData()
        for model in MODELS:
            table = model.__table__.to_metadata(metadata)
            if self.engine.dialect.name == "sqlite":
                for column in table.columns:
                    if isinstance(column.type, (JSONB, ARRAY)):
                        column.type = JSON()
                for index in table.indexes:
                    where = index.dialect_options["postgresql"].get("where")
                    if where is not None:
                        index.dialect_options["sqlite"]["where"] = where
        metadata.create_all(self.engine)
        self.factory = sessionmaker(bind=self.engine, autoflush=False)
        self.db = self.factory()
        self.user = User(id=uuid.uuid4(), username=str(uuid.uuid4()),
                         email=f"{uuid.uuid4()}@example.invalid", hashed_password="测试")
        self.db.add(self.user)
        self.db.commit()
        self.session = self.new_session()
        self.conversation = ConversationService.__new__(ConversationService)
        self.conversation.session_memory = Mock()

    def create_engine(self):
        engine = create_engine("sqlite:///:memory:")
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, record):
            connection.execute("PRAGMA foreign_keys=ON")
        return engine

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def new_session(self, **kwargs):
        session = ChatSession(id=uuid.uuid4(), user_id=self.user.id, title="测试会话", **kwargs)
        self.db.add(session)
        self.db.commit()
        return session

    def expire(self):
        self.session.expires_at = self.now
        self.db.commit()

    def test_new_session_has_24_hour_ttl(self):
        self.assertAlmostEqual((self.session.expires_at - self.session.created_at).total_seconds(), 86400, delta=1)

    def test_new_user_message_renews_ttl(self):
        self.session.expires_at = self.now + timedelta(minutes=1)
        self.db.commit()
        self.conversation.save_user_message(self.db, self.session, str(uuid.uuid4()), "新消息")
        self.assertEqual(self.session.expires_at, session_expiry_time(self.session.updated_at))

    def test_duplicate_turn_does_not_renew_ttl(self):
        turn = str(uuid.uuid4())
        first = self.conversation.save_user_message(self.db, self.session, turn, "原消息")
        expiry = self.session.expires_at
        duplicate = self.conversation.save_user_message(self.db, self.session, turn, "重试")
        self.assertEqual(first.id, duplicate.id)
        self.assertEqual(self.session.expires_at, expiry)

    def test_assistant_message_renews_in_same_transaction(self):
        original_expiry = self.now + timedelta(minutes=1)
        self.session.expires_at = original_expiry
        self.db.commit()
        self.conversation.stage_assistant_message(
            self.db, session_id=str(self.session.id), user_id=str(self.user.id),
            turn_id=str(uuid.uuid4()), content="助手消息")
        self.assertEqual(self.session.expires_at, session_expiry_time(self.session.updated_at))
        self.db.rollback()
        self.assertEqual(self.session.expires_at, original_expiry)
        self.assertEqual(self.db.query(ChatMessage).count(), 0)

    def test_assistant_save_commits_renewal(self):
        self.conversation.save_assistant_message(
            self.db, str(self.session.id), str(self.user.id), str(uuid.uuid4()), "已交付")
        self.db.expire_all()
        self.assertEqual(self.session.expires_at, session_expiry_time(self.session.updated_at))
        self.assertEqual(self.db.query(ChatMessage).count(), 1)

    def test_expired_session_cannot_read_or_resume_writes(self):
        self.expire()
        with self.assertRaises(ConversationNotFoundError):
            self.conversation.require_session(self.db, str(self.session.id), str(self.user.id))
        with self.assertRaises(ConversationNotFoundError):
            self.conversation.save_user_message(self.db, self.session, str(uuid.uuid4()), "不能复活")

    def test_redis_cannot_bypass_postgres_expiry(self):
        self.expire()
        memory = RedisSessionMemoryService.__new__(RedisSessionMemoryService)
        with self.assertRaises(LookupError):
            memory._require_owned_session(self.db, user_id=str(self.user.id), session_id=str(self.session.id))

    def test_list_and_detail_hide_expired_session_before_cleanup(self):
        from fastapi import HTTPException
        from router.session_router import get_messages, get_session, get_sessions
        self.expire()
        live = self.new_session()
        rows = asyncio.run(get_sessions(limit=50, offset=0, session_type=None, current_user=self.user, db=self.db))
        self.assertEqual([row.id for row in rows], [str(live.id)])
        for function in (get_session, get_messages):
            with self.subTest(function=function.__name__), self.assertRaises(HTTPException) as error:
                asyncio.run(function(session_id=str(self.session.id), current_user=self.user, db=self.db))
            self.assertEqual(error.exception.status_code, 404)

    def test_title_and_summary_updates_do_not_renew(self):
        expiry = self.session.expires_at
        self.session.title = "新标题"
        self.session.semantic_context_summary = {"summary": "后台更新"}
        self.db.commit()
        self.assertEqual(self.session.expires_at, expiry)

class SessionExpirySchedulerTests(unittest.IsolatedAsyncioTestCase):
    def test_cleanup_registered_every_minute(self):
        from service.scheduler_service import SchedulerService
        scheduler = object.__new__(SchedulerService)
        scheduler._scheduler = MagicMock()
        scheduler._scheduler.running = False
        scheduler.start()
        job = next(call for call in scheduler._scheduler.add_job.call_args_list
                   if call.kwargs.get("id") == "expired_sessions_cleanup")
        self.assertEqual(job.args[1].interval.total_seconds(), 60)
        self.assertEqual(job.kwargs["max_instances"], 1)

    async def test_startup_cleans_expired_sessions(self):
        from service.scheduler_service import init_scheduler
        scheduler = MagicMock()
        scheduler._cleanup_web_reader_cache = AsyncMock()
        scheduler._cleanup_expired_sessions = AsyncMock()
        with patch("service.scheduler_service.get_scheduler_service", return_value=scheduler):
            await init_scheduler()
        scheduler._cleanup_expired_sessions.assert_awaited_once()
        self.assertEqual(scheduler.mock_calls[-1][0], "start")


if __name__ == "__main__":
    unittest.main()
