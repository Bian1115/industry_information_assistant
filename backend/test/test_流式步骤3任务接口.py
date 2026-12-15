"""流式方案步骤 3：提交、查询、订阅、取消接口。

真实 PostgreSQL 隔离库（STAGE3_POSTGRES=1 + STAGE2_POSTGRES_ADMIN_URL）、真实 uvicorn 长连接、
真实 Cookie 鉴权与写请求来源检查；模型输出用替身，不调用真实模型。
"""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
import uvicorn
from fastapi import Depends, FastAPI
from sqlalchemy import delete, func, select

# 先导入基线夹具：它把 backend/app 加入导入路径。
from test_空库基线迁移 import migrated_database  # noqa: F401  夹具
from test_阶段4任务提交 import submission  # noqa: F401  夹具
from core import security
from core.cookie_auth import AUTH_COOKIE_NAME, configure_browser_security
from models import ChatMessage, ChatSession, Task, TaskEvent, User
from router.auth_router import get_current_user_required
from router import 任务路由
from service import 任务事件订阅 as subscription
from service import 任务执行器 as worker
from service import 聊天任务执行 as chat
from service.research_events import ResearchEventRecorder, finish_task, lock_task
from service.research_events import task_event

KEY = 'stream-step3-test-key-0123456789abcdef0123456789'


# ---------- 夹具与工具 ----------

def sse(response):
    """按 SSE 规范切分：空行结束一条消息；冒号开头为注释。"""
    event = {}
    for line in response.iter_lines():
        if line == '':
            if event:
                yield event
            event = {}
        elif line.startswith(':'):
            event['comment'] = line[1:].strip()
        else:
            key, _, value = line.partition(':')
            event[key] = value[1:] if value.startswith(' ') else value
    if event:
        yield event


def business(events):
    """业务事件统一为 message，类型放在 data.event_type；补出 event 便于断言。"""
    import json
    rows = []
    for e in events:
        if 'id' in e:
            assert 'event' not in e
            rows.append({**e, 'event': json.loads(e['data'])['event_type']})
    return rows


class Api:
    def __init__(self, base, factory, uid, sid):
        self.base, self.factory, self.uid, self.sid = base, factory, uid, sid
        self.client = httpx.Client(base_url=base, timeout=10)

    def token(self, uid=None):
        return security.create_access_token({'sub': str(uid or self.uid), 'token_version': 0})

    def headers(self, uid=None, **extra):
        return {'Cookie': f'{AUTH_COOKIE_NAME}={self.token(uid)}', 'Origin': self.base, **extra}

    def submit(self, turn=None, question='问题', sid=None, uid=None):
        return self.client.post(f'/sessions/{sid or self.sid}/tasks', headers=self.headers(uid),
                                json={'task_type': 'chat', 'turn_id': str(turn or uuid4()),
                                      'input': {'question': question, 'search_web': False, 'search_knowledge': False}})

    def stream(self, task_id, *, sid=None, uid=None, **kwargs):
        headers = self.headers(uid, **kwargs.pop('headers', {}))
        return self.client.stream('GET', f'/sessions/{sid or self.sid}/tasks/{task_id}/stream',
                                  headers=headers, **kwargs)

    def new_user(self):
        uid, sid = uuid4(), uuid4()
        with self.factory.begin() as db:
            db.add(User(id=uid, username=str(uid), email=f'{uid}@example.invalid', hashed_password='x'))
            db.flush()
            db.add(ChatSession(id=sid, user_id=uid))
        return uid, sid

    def new_session(self):
        sid = uuid4()
        with self.factory.begin() as db:
            db.add(ChatSession(id=sid, user_id=self.uid))
        return sid


@pytest.fixture
def api(submission, monkeypatch):
    factory, uid, sid, _ = submission
    # 隔离库按模块共享：清掉前面用例留下的任务，避免领取到别的用例的排队任务。
    with factory.begin() as db:
        db.execute(delete(Task))
    monkeypatch.setattr(security, 'SECRET_KEY', KEY)
    monkeypatch.setenv('TASK_STREAM_POLL_SECONDS', '0.05')
    monkeypatch.setenv('TASK_STREAM_HEARTBEAT_SECONDS', '1')
    monkeypatch.setenv('LANGFUSE_ENABLED', '0')
    monkeypatch.setenv('EVAL_TRACE_ENABLED', '0')
    monkeypatch.delenv('AUTH_ALLOWED_ORIGINS', raising=False)
    app = FastAPI()
    configure_browser_security(app)
    app.state.research_checkpointer = None
    app.include_router(任务路由.router, dependencies=[Depends(get_current_user_required)])
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning', lifespan='off'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        assert time.time() < deadline, 'uvicorn 未启动'
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    client = Api(f'http://127.0.0.1:{port}', factory, uid, sid)
    try:
        yield client
    finally:
        client.client.close()
        server.should_exit = True
        thread.join(10)


def claim():
    task = worker.claim_next_task('chat', '测试进程-1')
    assert task is not None
    return task


def emit(task, text):
    recorder = ResearchEventRecorder(task_id=task.id, session_id=task.session_id, user_id=task.user_id, lease=task.lease)
    return recorder.record({'type': 'content_delta', 'attempt': task.attempt, 'item_type': 'answer',
                            'item_id': f'chat:{task.id}:answer', 'parent_item_id': f'task:{task.id}',
                            'payload': {'content': text}})


def complete(factory, task):
    with factory() as db:
        row = lock_task(db, task.id)
        recorder = ResearchEventRecorder(task_id=task.id, session_id=task.session_id, user_id=task.user_id, lease=task.lease)
        recorder.record_in_session(db, task_event(task.id, task.attempt, 'task_completed', answer='完成'))
        row.status, row.owner_id, row.lease_until = 'completed', None, None
        db.commit()


def wait_status(factory, task_id, expected, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with factory() as db:
            row = db.get(Task, UUID(str(task_id)))
            if row is not None and row.status == expected:
                return row
        time.sleep(0.05)
    raise AssertionError(f'任务未在 {timeout}s 内进入 {expected}')


@pytest.fixture
def executor(monkeypatch):
    """真实执行器 + 替身模型：每段输出前等待测试放行。"""
    gate = threading.Event()
    started = threading.Event()

    async def chunks(question, documents, history, user_id):
        yield {'item_type': 'answer', 'content': '第一段'}
        started.set()
        await asyncio.to_thread(gate.wait, 20)
        yield {'item_type': 'answer', 'content': '第二段'}

    monkeypatch.setattr(chat, 'get_services', lambda: {'chat_service': SimpleNamespace(generate_chunks=chunks)})
    monkeypatch.setattr(chat, '_documents', lambda *a: [])
    monkeypatch.setattr(worker, 'POLL_SECONDS', 0.05)
    stop = threading.Event()
    ready = threading.Event()

    def run():
        async def main():
            instance = worker.TaskExecutor(None)
            await instance.start()
            ready.set()
            while not stop.is_set():
                await asyncio.sleep(0.05)
            await instance.stop()
        asyncio.run(main())

    holder = SimpleNamespace(gate=gate, started=started, thread=None)

    def start():
        holder.thread = threading.Thread(target=run, daemon=True)
        holder.thread.start()
        assert ready.wait(10)

    holder.start = start
    try:
        yield holder
    finally:
        gate.set()
        stop.set()
        if holder.thread:
            holder.thread.join(30)


# ---------- 1、2：提交 ----------

def test_提交立即返回且同轮只建一个任务(api):
    turn = uuid4()
    began = time.monotonic()
    first = api.submit(turn)
    elapsed = time.monotonic() - began
    assert first.status_code == 201 and elapsed < 1, (first.status_code, elapsed)
    body = first.json()
    assert body['kind'] == 'task' and body['created'] is True and body['status'] == 'queued'
    again = api.submit(turn)
    assert again.status_code == 200 and again.json()['task_id'] == body['task_id'] and again.json()['created'] is False

    turn2 = uuid4()
    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(lambda _: api.submit(turn2), range(10)))
    assert {r.status_code for r in results} <= {200, 201}
    assert sum(r.status_code == 201 for r in results) == 1
    assert len({r.json()['task_id'] for r in results}) == 1
    with api.factory() as db:
        for t in (turn, turn2):
            assert db.scalar(select(func.count()).select_from(Task).where(Task.turn_id == t)) == 1
            assert db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.turn_id == t)) == 1

    view = api.client.get(f"/sessions/{api.sid}/tasks/{body['task_id']}", headers=api.headers()).json()
    assert set(view) == {'task_id', 'task_type', 'status', 'attempt', 'last_seq', 'error_code',
                         'error_message', 'cancel_requested', 'answer_message_id'}
    assert view['status'] == 'queued' and view['last_seq'] == 0


def test_提交参数错误(api):
    bad = api.client.post(f'/sessions/{api.sid}/tasks', headers=api.headers(),
                          json={'task_type': 'chat', 'turn_id': str(uuid4()), 'input': {'question': ''}})
    assert bad.status_code == 422
    unknown = api.client.post(f'/sessions/{api.sid}/tasks', headers=api.headers(),
                              json={'task_type': 'other', 'turn_id': str(uuid4()), 'input': {}})
    assert unknown.status_code == 422
    assert api.submit(sid=uuid4()).status_code == 404
    assert api.client.get('/sessions/非法/tasks/' + str(uuid4()), headers=api.headers()).status_code == 400


# ---------- 3、4、7：补发、心跳、续传、终态 ----------

def test_补发心跳终态关闭与续传(api):
    task_id = api.submit().json()['task_id']
    task = claim()
    for text in ('甲', '乙', '丙'):
        emit(task, text)
    received = []
    with api.stream(task_id) as response:
        assert response.status_code == 200
        assert response.headers['content-type'].startswith('text/event-stream')
        assert response.headers['cache-control'] == 'no-cache' and response.headers['x-accel-buffering'] == 'no'
        heartbeats, comments = [], []
        started = time.monotonic()
        for event in sse(response):
            received.append(event)
            if event.get('comment') == 'heartbeat':
                comments.append(time.monotonic())
            if event.get('event') == 'heartbeat':
                assert 'id' not in event
                heartbeats.append(time.monotonic())
                if len(heartbeats) == 2:
                    complete(api.factory, task)
            assert time.monotonic() - started < 15, '订阅未在终态后关闭'
    assert received[0] == {'retry': '3000'}
    ids = [int(e['id']) for e in business(received)]
    assert ids == [1, 2, 3, 4]
    assert business(received)[-1]['event'] == 'task_completed'
    assert len(comments) >= 2 and len(heartbeats) >= 2
    assert 0.8 <= heartbeats[1] - heartbeats[0] <= 2.0
    with api.factory() as db:
        assert db.scalar(select(func.count()).select_from(TaskEvent).where(TaskEvent.task_id == UUID(task_id))) == 4

    # 断开后带 Last-Event-ID 续传：只补发之后的事件；任务已结束，补发完即关闭。
    with api.stream(task_id, headers={'Last-Event-ID': '2'}) as response:
        assert [int(e['id']) for e in business(sse(response))] == [3, 4]
    with api.stream(task_id, params={'after_seq': '2'}) as response:
        assert [int(e['id']) for e in business(sse(response))] == [3, 4]
    with api.stream(task_id, headers={'Last-Event-ID': '3'}, params={'after_seq': '1'}) as response:
        assert [int(e['id']) for e in business(sse(response))] == [4]
    with api.stream(task_id, params={'after_seq': '4'}) as response:
        assert business(sse(response)) == []
    for bad in ('x', '-1', '5', '1.5'):
        with api.stream(task_id, params={'after_seq': bad}) as response:
            assert response.status_code == 400, bad


def test_失败终态补发后关闭(api):
    task_id = api.submit().json()['task_id']
    task = claim()
    emit(task, '甲')
    finish_task(task.lease, reason='替身失败', error_code='task_execution_failed')
    with api.stream(task_id) as response:
        events = business(sse(response))
    assert [e['event'] for e in events] == ['content_delta', 'task_failed']


# ---------- 5：越权 ----------

def test_越权未登录与跨站写入被拒绝(api):
    task_id = api.submit().json()['task_id']
    other_uid, other_sid = api.new_user()
    paths = [f'/sessions/{api.sid}/tasks/{task_id}', f'/sessions/{api.sid}/tasks/{task_id}/stream',
             f'/sessions/{api.sid}/tasks/{task_id}/research-state']
    for path in paths:
        assert api.client.get(path, headers=api.headers(other_uid)).status_code == 404, path
        assert api.client.get(path, headers={'Origin': api.base}).status_code == 401, path
    # 用户 B 用自己的会话编号拼 A 的任务编号；A 用自己的另一个会话拼该任务。
    assert api.client.get(f'/sessions/{other_sid}/tasks/{task_id}/stream', headers=api.headers(other_uid)).status_code == 404
    second = api.new_session()
    assert api.client.get(f'/sessions/{second}/tasks/{task_id}/stream', headers=api.headers()).status_code == 404
    assert api.client.post(f'/sessions/{api.sid}/tasks/{task_id}/cancel', headers=api.headers(other_uid)).status_code == 404
    assert api.submit(sid=api.sid, uid=other_uid).status_code == 404
    # 跨站来源和缺少来源的写请求在进入接口前被拒绝。
    evil = api.headers(Origin='https://evil.example')
    assert api.client.post(f'/sessions/{api.sid}/tasks/{task_id}/cancel', headers=evil).status_code == 403
    no_origin = {'Cookie': f'{AUTH_COOKIE_NAME}={api.token()}'}
    assert api.client.post(f'/sessions/{api.sid}/tasks', headers=no_origin,
                           json={'task_type': 'chat', 'turn_id': str(uuid4()), 'input': {'question': 'x'}}).status_code == 403
    with api.factory() as db:
        assert db.get(Task, UUID(task_id)).cancel_requested_at is None
    # 聊天任务没有研究状态。
    assert api.client.get(paths[2], headers=api.headers()).status_code == 400


# ---------- 6：断开后任务继续 ----------

def test_浏览器断开后任务继续执行(api, executor, monkeypatch):
    calls = []
    original = subscription.read_batch

    def counted(*args):
        calls.append(time.monotonic())
        return original(*args)
    monkeypatch.setattr(subscription, 'read_batch', counted)
    executor.start()
    task_id = api.submit(question='断开测试').json()['task_id']
    assert executor.started.wait(10)
    with api.stream(task_id) as response:
        seen = []
        for event in sse(response):
            if 'id' in event:
                seen.append(event)
                if '"event_type":"content_delta"' in event['data']:
                    break
    # 连接已关闭：服务端订阅停止读取；任务不受影响。
    time.sleep(0.5)
    before = len(calls)
    time.sleep(0.5)
    assert len(calls) == before, '断开后订阅仍在轮询'
    executor.gate.set()
    wait_status(api.factory, task_id, 'completed')
    with api.factory() as db:
        answer = db.scalar(select(ChatMessage).where(ChatMessage.task_id == UUID(task_id), ChatMessage.role == 'assistant'))
        assert answer.content == '第一段第二段'
    last = seen[-1]['id']
    with api.stream(task_id, headers={'Last-Event-ID': last}) as response:
        rest = business(sse(response))
    ids = [int(last)] + [int(e['id']) for e in rest]
    assert ids == list(range(int(last), int(last) + len(ids)))
    assert rest[-1]['event'] == 'task_completed'
    view = api.client.get(f'/sessions/{api.sid}/tasks/{task_id}', headers=api.headers()).json()
    assert view['status'] == 'completed' and view['answer_message_id'] == str(answer.id)


# ---------- 8：取消 ----------

def test_运行中取消与重复取消(api, executor):
    executor.start()
    task_id = api.submit().json()['task_id']
    assert executor.started.wait(10)
    url = f'/sessions/{api.sid}/tasks/{task_id}/cancel'
    with api.stream(task_id) as response:
        first = api.client.post(url, headers=api.headers())
        assert first.status_code == 202
        events = business(sse(response))
    assert events[-1]['event'] == 'task_failed' and '"error_code":"cancelled"' in events[-1]['data']
    wait_status(api.factory, task_id, 'cancelled')
    again = api.client.post(url, headers=api.headers())
    assert again.status_code == 202 and again.json()['status'] == 'cancelled'


def test_排队中取消(api, executor):
    task_id = api.submit().json()['task_id']
    response = api.client.post(f'/sessions/{api.sid}/tasks/{task_id}/cancel', headers=api.headers())
    assert response.status_code == 202 and response.json()['status'] == 'queued'
    executor.start()
    row = wait_status(api.factory, task_id, 'cancelled')
    assert not executor.started.is_set()
    with api.stream(task_id) as stream:
        events = business(sse(stream))
    assert [e['event'] for e in events] == ['task_failed']
    assert row.error_code == 'cancelled'


# ---------- 9：订阅中途删除会话 ----------

def test_订阅中途删除会话(api):
    task_id = api.submit().json()['task_id']
    task = claim()
    emit(task, '甲')
    with api.stream(task_id) as response:
        events = []
        for event in sse(response):
            events.append(event)
            if event.get('id') == '1':
                with api.factory.begin() as db:
                    db.execute(delete(ChatSession).where(ChatSession.id == api.sid))
    assert response.status_code == 200 and [e.get('id') for e in business(events)] == ['1']
    assert api.client.get(f'/sessions/{api.sid}/tasks/{task_id}', headers=api.headers()).status_code == 404
