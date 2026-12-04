"""阶段 1 的离线验收：退役接口、聊天请求及会话摘要处理边界。"""
import json
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from fastapi.testclient import TestClient
from sqlalchemy import JSON, MetaData, create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import sessionmaker

import app_main
from core.time_utils import utc_now
from models.chat import ChatMessage, ChatSession, MemoryJob
from models.user import User
from service import semantic_context_service as summaries
from service.chat_service import ChatService
from service.session_summarization import SessionSummaryConfig
from test_会话滚动摘要 import FakeTokenCounter


def record(name, value):
    """验收运行器可指定原始结果目录，保存发送给模型的参数和观测结果。"""
    directory = os.getenv('STAGE1_EVIDENCE_DIR')
    if directory:
        (Path(directory) / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


class RemovedFeatureTests(unittest.TestCase):
    def test_removed_routes_return_404_without_database_or_authentication(self):
        # 不进入 lifespan，避免启动真实数据库维护任务。
        client = TestClient(app_main.app)
        self.addCleanup(client.close)
        paths = ['/memories', '/memories/search', '/memories/context',
                 '/research/legacy/checkpoints', f'/research/legacy/checkpoint/{uuid4()}',
                 f'/research/legacy/medical/{uuid4()}', f'/research/legacy/medical/{uuid4()}/export']
        results = []
        for path in paths:
            response = client.get(path)
            results.append({'path': path, 'status': response.status_code})
            self.assertEqual(response.status_code, 404)
        self.assertFalse(any(path.startswith(('/memories', '/research/legacy'))
                             for path in app_main.app.openapi()['paths']))
        record('退役接口HTTP记录.json', results)

    def test_chat_request_has_history_and_no_long_term_memory(self):
        service = ChatService.__new__(ChatService)
        service.openai_api_key = 'offline-test'
        service.openai_base_url = 'https://example.invalid'
        service.openai_model = 'offline-test'
        def chunk(content=None, finish=None):
            return SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content=content), finish_reason=finish)])
        client = Mock()
        client.chat.completions.create.return_value = iter([
            chunk('测试回答'), chunk(finish='stop')])
        saved = Mock()
        with patch('service.chat_service.create_openai_client', return_value=client):
            output = list(service.get_chat_completion('继续介绍项目', [],
                history_messages=[{'role': 'user', 'content': '当前会话项目背景'}],
                user_id=str(uuid4()), on_complete=saved))
        request = client.chat.completions.create.call_args.kwargs
        prompt = request['messages'][0]['content']
        self.assertIn('当前会话项目背景', prompt)
        self.assertNotIn('记忆', prompt)
        first = json.loads(output[0].split('data: ', 1)[1])
        self.assertEqual(first['content'], '测试回答')
        self.assertIn('[DONE]', ''.join(output))
        saved.assert_called_once_with('测试回答', '')
        record('普通聊天模型调用记录.json', {'mode': '模拟模型，真实聊天生成器',
            'request': request, 'sse': output, 'saved': saved.call_args.args})


class SummaryWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='阶段1摘要-')
        self.addCleanup(self.temporary.cleanup)
        self.engine = create_engine('sqlite:///' + str(Path(self.temporary.name) / '摘要.sqlite'))
        self.addCleanup(self.engine.dispose)
        @event.listens_for(self.engine, 'connect')
        def foreign_keys(connection, _):
            connection.execute('PRAGMA foreign_keys=ON')
        metadata = MetaData()
        for model in (User, ChatSession, ChatMessage, MemoryJob):
            table = model.__table__.to_metadata(metadata)
            for column in table.columns:
                if isinstance(column.type, JSONB):
                    column.type = JSON()
            for index in table.indexes:
                where = index.dialect_options['postgresql'].get('where')
                if where is not None:
                    index.dialect_options['sqlite']['where'] = where
        metadata.create_all(self.engine)
        self.factory = sessionmaker(bind=self.engine)
        self.user_id, self.session_id = uuid4(), uuid4()
        with self.factory.begin() as db:
            db.add(User(id=self.user_id, username='阶段1验收', email='stage1@example.invalid', hashed_password='test'))
            db.flush()
            db.add(ChatSession(id=self.session_id, user_id=self.user_id))
        patcher = patch.object(summaries, 'SessionLocal', self.factory)
        patcher.start()
        self.addCleanup(patcher.stop)

    def job(self, operation='semantic_context', **values):
        job_id = uuid4()
        with self.factory.begin() as db:
            db.add(MemoryJob(id=job_id, user_id=self.user_id, session_id=self.session_id,
                operation_type=operation, idempotency_key=str(job_id), **values))
        return job_id

    def test_claim_and_stale_recovery_only_touch_summary_jobs(self):
        stale = utc_now() - timedelta(minutes=11)
        other = self.job('add', status='running', locked_at=stale)
        summary = self.job(status='running', locked_at=stale)
        pending_other = self.job('delete')
        self.assertEqual(summaries._claim_semantic_context_jobs(10), [str(summary)])
        with self.factory() as db:
            self.assertEqual(db.get(MemoryJob, other).status, 'running')
            self.assertEqual(db.get(MemoryJob, pending_other).status, 'pending')
            self.assertEqual(db.get(MemoryJob, summary).attempts, 1)

    def test_executor_ignores_other_job_types(self):
        job_id = self.job('add', status='running')
        with patch.object(summaries, 'execute_semantic_context_job') as execute:
            summaries._execute_semantic_context_job(str(job_id))
        execute.assert_not_called()
        with self.factory() as db:
            self.assertEqual(db.get(MemoryJob, job_id).status, 'running')

    def test_retry_then_success_commits_and_invalidates_cache(self):
        job_id = self.job()
        summaries._claim_semantic_context_jobs(10)
        with patch.object(summaries, 'execute_semantic_context_job', side_effect=RuntimeError('模拟摘要执行失败')):
            summaries._execute_semantic_context_job(str(job_id))
        with self.factory.begin() as db:
            job = db.get(MemoryJob, job_id)
            self.assertEqual(job.status, 'retry')
            self.assertIsNone(job.locked_at)
            self.assertIn('模拟摘要执行失败', job.last_error)
            self.assertEqual(db.get(ChatSession, self.session_id).semantic_context_status, 'retry')
            job.next_attempt_at = utc_now() - timedelta(seconds=1)
        self.assertEqual(summaries._claim_semantic_context_jobs(10), [str(job_id)])
        with patch('service.session_memory_service.get_session_memory_service') as cache:
            summaries._execute_semantic_context_job(str(job_id))
        with self.factory() as db:
            self.assertEqual(db.get(MemoryJob, job_id).status, 'succeeded')
            self.assertEqual(db.get(MemoryJob, job_id).attempts, 2)
        cache.return_value.invalidate.assert_called_once_with(user_id=str(self.user_id), session_id=str(self.session_id))

    def test_exhausted_retry_marks_summary_failed(self):
        job_id = self.job(status='running', attempts=6)
        with patch.object(summaries, 'execute_semantic_context_job', side_effect=RuntimeError('持续失败')):
            summaries._execute_semantic_context_job(str(job_id))
        with self.factory() as db:
            self.assertEqual(db.get(MemoryJob, job_id).status, 'dead')
            self.assertEqual(db.get(ChatSession, self.session_id).semantic_context_status, 'failed')

    def test_long_conversation_summary_survives_reopening_database(self):
        now = utc_now()
        ids = [uuid4() for _ in range(20)]
        with self.factory.begin() as db:
            for index, message_id in enumerate(ids):
                db.add(ChatMessage(id=message_id, session_id=self.session_id, turn_id=uuid4(),
                    role='user' if index % 2 == 0 else 'assistant',
                    content=f'M{index:03d}' + 'x' * 16, created_at=now + timedelta(seconds=index)))
        prompts = []
        service = summaries.SemanticContextService(
            config=SessionSummaryConfig(context_window=20000, trigger_fraction=0.02, max_output_tokens=128),
            token_counter=FakeTokenCounter(), completion=lambda prompt: prompts.append(prompt) or '有效会话摘要')
        with patch.object(summaries, 'get_semantic_context_service', return_value=service):
            with self.factory() as db:
                result = summaries.prepare_semantic_context(db, user_id=str(self.user_id), session_id=str(self.session_id))
            self.engine.dispose()
            with self.factory() as db:
                session = db.get(ChatSession, self.session_id)
                self.assertEqual(session.semantic_context_summary['summary'], '有效会话摘要')
                self.assertEqual(session.semantic_context_last_message_id, ids[9])
                self.assertEqual(db.query(ChatMessage).count(), 20)
                again = summaries.prepare_semantic_context(db, user_id=str(self.user_id), session_id=str(self.session_id))
        self.assertTrue(result.metrics['triggered'])
        self.assertEqual(result.summarized_messages, 10)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(again.messages, result.messages)
        record('长对话摘要调用及持久化记录.json', {'mode': 'SQLite 文件数据库＋固定模型替身；每字符一个测试 token',
            'prompt': prompts[0], 'metrics': result.metrics, 'summary': '有效会话摘要',
            'messages_after_reopen': again.messages, 'raw_message_count': 20})
