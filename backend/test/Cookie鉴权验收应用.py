"""使用隔离数据库验收生产认证、会话路由和测试专用订阅探针。"""
import os
import sys
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'backend/app'), str(ROOT / 'backend')]

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import JSON, MetaData, create_engine, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import models
from core import security
from core.cookie_auth import configure_browser_security
from core.database import Base, get_db
from core.ownership import require_owned_task
from core.time_utils import utc_now
from eval.runtime.数据库护栏 import validate_sqlalchemy_target, 验收库前缀
from models.chat import ChatSession
from models.task import Task
from models.user import User
from router.auth_router import get_current_user_required, router as auth_router
from router.session_router import router as session_router

USER_A = UUID('a1111111-1111-4111-8111-111111111111')
USER_B = UUID('b2222222-2222-4222-8222-222222222222')
SESSION_A = UUID('aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa')
SESSION_A2 = UUID('aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa2')
SESSION_B = UUID('bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb')
TASK_A = 'aaaaaaaa-1111-4111-8111-111111111111'
TASK_B = 'bbbbbbbb-1111-4111-8111-111111111111'


def _create_postgresql_engine():
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        raise ValueError('COOKIE_ACCEPTANCE_PG=1 需要设置 DATABASE_URL')
    target = validate_sqlalchemy_target(database_url, source='Cookie 验收 DATABASE_URL')
    if (target.get_backend_name() != 'postgresql'
            or not (target.database or '').startswith(验收库前缀)
            or target.query.get('dbname', target.database) != target.database):
        raise ValueError(f'Cookie 验收 DATABASE_URL 必须指向库名以 {验收库前缀} 开头的 PostgreSQL 临时库')
    return create_engine(target)


def _create_sqlite_tables(engine):
    metadata = MetaData()
    for table in Base.metadata.sorted_tables:
        copied = table.to_metadata(metadata)
        for column in copied.columns:
            if isinstance(column.type, (JSONB, ARRAY)):
                column.type = JSON()
        for index in copied.indexes:
            where = index.dialect_options['postgresql'].get('where')
            if where is not None:
                index.dialect_options['sqlite']['where'] = where
    metadata.create_all(engine)


def create_acceptance_app(*, serve_frontend=False):
    use_postgres = os.getenv('COOKIE_ACCEPTANCE_PG') == '1'
    if use_postgres:
        engine = _create_postgresql_engine()
    else:
        engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    try:
        if not use_postgres:
            _create_sqlite_tables(engine)
        return _build_acceptance_app(engine, use_postgres=use_postgres, serve_frontend=serve_frontend)
    except BaseException:
        engine.dispose()
        raise


def _build_acceptance_app(engine, *, use_postgres, serve_frontend):
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    hashed = security.get_password_hash('Cookie-test-password-2026')
    with factory() as db:
        if use_postgres:
            # 只列出验收直接写入的 ORM 表。清空和插入种子数据由同一次提交生效。
            format_table = engine.dialect.identifier_preparer.format_table
            tables = ', '.join(format_table(model.__table__) for model in (User, ChatSession, Task))
            db.execute(text(f'TRUNCATE {tables} RESTART IDENTITY CASCADE'))
        db.add_all([
            User(id=USER_A, username='cookie_user_a', email='cookie_a@example.com', hashed_password=hashed),
            User(id=USER_B, username='cookie_user_b', email='cookie_b@example.com', hashed_password=hashed),
        ])
        db.flush()
        db.add_all([
            ChatSession(id=SESSION_A, user_id=USER_A, title='甲的验收会话'),
            ChatSession(id=SESSION_A2, user_id=USER_A, title='甲的另一会话'),
            ChatSession(id=SESSION_B, user_id=USER_B, title='乙的验收会话'),
        ])
        db.flush()
        db.add_all([
            Task(id=UUID(TASK_A), session_id=SESSION_A, user_id=USER_A, turn_id=uuid4(), input_payload={"query":"测试", "research_context":{}}, task_type="research", status="running"),
            Task(id=UUID(TASK_B), session_id=SESSION_B, user_id=USER_B, turn_id=uuid4(), input_payload={"query":"测试", "research_context":{}}, task_type="research", status="running"),
        ])
        db.commit()

    def database():
        with factory() as db:
            yield db

    api = FastAPI()
    api.dependency_overrides[get_db] = database
    api.include_router(auth_router)
    api.include_router(session_router)

    @api.get('/sessions/{session_id}/tasks/{task_id}/stream')
    def subscription_probe(session_id: str, task_id: str,
                           user=Depends(get_current_user_required), db=Depends(get_db)):
        try:
            task = db.get(Task, UUID(task_id))
        except ValueError:
            task = None
        require_owned_task(db, session_id=session_id, user_id=user.id, task=task)
        return StreamingResponse(iter(['event: authorized\ndata: {"authorized":true}\n\n']),
                                 media_type='text/event-stream')

    # 聊天壳页面会查询知识库；本验收不访问真实检索服务。
    @api.get('/knowledge-bases')
    def empty_knowledge(user=Depends(get_current_user_required)):
        return []

    app = FastAPI()
    configure_browser_security(app)
    app.mount('/api', api)
    if serve_frontend:
        dist = ROOT / 'frontend/dist'
        app.mount('/assets', StaticFiles(directory=dist / 'assets'), name='assets')

        @app.get('/{path:path}')
        def frontend(path: str):
            return FileResponse(dist / 'index.html')
    app.state.factory = factory
    app.state.engine = engine
    return app


if __name__ == '__main__':
    import argparse
    import secrets
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument('--cert', required=True)
    parser.add_argument('--key', required=True)
    args = parser.parse_args()
    security.SECRET_KEY = secrets.token_urlsafe(48)
    uvicorn.run(create_acceptance_app(serve_frontend=True), host='127.0.0.1', port=18443,
                ssl_certfile=args.cert, ssl_keyfile=args.key, access_log=False)
