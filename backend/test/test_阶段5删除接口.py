"""删除接口保持同步空体204；PG契约沿用真实迁移隔离库。"""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select
from models import ChatSession, Task
from models.session_purge import SessionPurge
from router import session_router as route
from core.database import get_db
from router.auth_router import get_current_user_required
from service import session_retention_service as retention
from 阶段5测试数据 import stage5, seed_case, assert_absent


def client_for(uid):
    app = FastAPI(); app.include_router(route.router)
    app.dependency_overrides[get_current_user_required] = lambda: SimpleNamespace(id=uid)
    app.dependency_overrides[get_db] = lambda: object()
    return TestClient(app)


def test_204空体且只传标量给工作线程(monkeypatch):
    uid, sid = uuid4(), uuid4()
    threads = []
    def service(*args):
        assert args == (sid, str(uid))
        threads.append(threading.get_ident())
    monkeypatch.setattr(route, 'delete_session_with_purge', service)
    with client_for(uid) as client:
        response = client.delete(f'/sessions/{sid}')
    assert response.status_code == 204 and response.content == b'' and threads


@pytest.mark.parametrize('code', [400, 404, 503, 500])
def test_错误映射与重试响应头(monkeypatch, code):
    error = HTTPException(code, '受控错误', headers={'Retry-After': '1'} if code == 503 else None)
    monkeypatch.setattr(route, 'delete_session_with_purge', Mock(side_effect=error))
    with client_for(uuid4()) as client:
        response = client.delete('/sessions/' + str(uuid4()))
    assert response.status_code == code
    assert response.headers.get('Retry-After') == ('1' if code == 503 else None)


def test_非法UUID不调用删除服务(monkeypatch):
    service = Mock(); monkeypatch.setattr(route, 'delete_session_with_purge', service)
    with client_for(uuid4()) as client: response = client.delete('/sessions/非法编号')
    assert response.status_code == 400; service.assert_not_called()


def test_事务A实际提交前接口不返回(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def service(*a):
        entered.set(); assert release.wait(5)
    monkeypatch.setattr(route, 'delete_session_with_purge', service)
    async def exercise():
        work = asyncio.create_task(route.delete_session(str(uuid4()), SimpleNamespace(id=uuid4()), object()))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert not work.done()
        finally: release.set()
        assert await work is None
    asyncio.run(exercise())


def test_手动未过期会话完整级联及重复DELETE(stage5):
    uid, sid, tids = seed_case(stage5, expired=False)
    with client_for(uid) as client:
        for _ in range(2):
            response = client.delete(f'/sessions/{sid}')
            assert response.status_code == 204 and response.content == b''
    assert_absent(stage5, sid, tids)
    with stage5.factory() as db:
        purge = db.get(SessionPurge, sid)
        assert set(purge.task_ids) == set(tids) and purge.status == 'done' and purge.attempts == 1


@pytest.mark.parametrize('kind', ['他人', '过期', '不存在', '他人清单'])
def test_归属有效期及清单归属契约(stage5, kind):
    uid, sid, tids = seed_case(stage5, expired=kind == '过期', rich=False)
    if kind == '不存在': sid = uuid4()
    if kind == '他人清单': retention.delete_session_with_purge(sid, uid)
    with client_for(uuid4() if kind in ('他人', '他人清单') else uid) as client:
        assert client.delete(f'/sessions/{sid}').status_code == 404


def test_空任务会话写空UUID数组(stage5):
    from 阶段5测试数据 import seed_task
    uid, sid, tids = seed_case(stage5, expired=False, rich=False)
    from sqlalchemy import delete
    with stage5.factory.begin() as db: db.execute(delete(Task).where(Task.session_id == sid))
    retention.delete_session_with_purge(sid, uid)
    with stage5.factory() as db:
        assert db.get(SessionPurge, sid).task_ids == []
        assert db.get(SessionPurge, sid).status == 'done'


def test_补清失败仍204且响应丢失重试复用清单(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False)
    original = stage5.memory.invalidate
    monkeypatch.setattr(stage5.memory, 'invalidate', Mock(side_effect=RuntimeError('受控Redis失败')))
    with client_for(uid) as client: assert client.delete(f'/sessions/{sid}').status_code == 204
    with stage5.factory() as db:
        row = db.get(SessionPurge, sid)
        assert row.status == 'failed' and row.attempts == 1 and set(row.task_ids) == set(tids)
    monkeypatch.setattr(stage5.memory, 'invalidate', original)
    with client_for(uid) as client: assert client.delete(f'/sessions/{sid}').status_code == 204
    with stage5.factory() as db: assert db.get(SessionPurge, sid).attempts == 2
    assert_absent(stage5, sid, tids)


def test_PG提交前不返回且清单与删除原子生效(stage5):
    from concurrent.futures import ThreadPoolExecutor
    from sqlalchemy import event
    from 阶段5测试数据 import directory
    uid, sid, tids = seed_case(stage5, expired=False)
    entered, release = threading.Event(), threading.Event()
    def mark(conn, cursor, statement, *args):
        if statement.startswith('DELETE FROM chat_sessions'): conn.info['阶段5删除'] = True
    def block_commit(conn):
        if conn.info.pop('阶段5删除', False):
            entered.set(); assert release.wait(5)
    event.listen(stage5.engine, 'after_cursor_execute', mark)
    event.listen(stage5.engine, 'commit', block_commit)
    def request():
        with client_for(uid) as client: return client.delete(f'/sessions/{sid}')
    try:
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(request)
            try:
                assert entered.wait(3)
                assert not future.done()
                with stage5.factory() as observer:
                    assert observer.get(ChatSession, sid) is not None
                    assert observer.get(SessionPurge, sid) is None
                assert directory(uid, sid).exists()
                assert stage5.memory.redis.values
            finally: release.set()
            assert future.result(timeout=5).status_code == 204
    finally:
        event.remove(stage5.engine, 'after_cursor_execute', mark)
        event.remove(stage5.engine, 'commit', block_commit)
    assert_absent(stage5, sid, tids)
