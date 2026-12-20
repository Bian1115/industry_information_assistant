from uuid import UUID
"""真实 Cookie/JWT、双用户 ORM 和 HTTP 路由验收，无外部模型调用。"""
import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pytest
from fastapi.testclient import TestClient
from Cookie鉴权验收应用 import (
    create_acceptance_app, security, USER_A, USER_B, SESSION_A, SESSION_A2,
    SESSION_B, TASK_A, TASK_B, User, ChatSession, Task, utc_now,
)
from core.cookie_auth import AUTH_COOKIE_NAME

ORIGIN = 'https://testserver'


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(security, 'SECRET_KEY', 'cookie-acceptance-only-' + 'x' * 48)
    monkeypatch.setenv('AUTH_ALLOWED_ORIGINS', '')
    app = create_acceptance_app()
    try:
        with TestClient(app, base_url=ORIGIN, headers={'Origin': ORIGIN}) as client:
            yield client
    finally:
        app.state.engine.dispose()


def login(client, username='cookie_user_a'):
    return client.post('/api/auth/login', json={'username': username, 'password': 'Cookie-test-password-2026'})


def stream_path(session=SESSION_A, task=TASK_A):
    return f'/api/sessions/{session}/tasks/{task}/stream'


def test_login_cookie_attributes_and_no_token_in_body(client):
    response = login(client)
    assert response.status_code == 200
    assert set(response.json()) == {'user'}
    header = response.headers['set-cookie']
    assert all(value in header for value in ['HttpOnly', 'Secure', 'SameSite=lax', 'Path=/', 'Max-Age='])
    assert response.headers['cache-control'] == 'no-store'
    assert client.get('/api/auth/me').json()['id'] == str(USER_A)


def test_register_cookie_and_duplicate_registration(client):
    body = {'username': 'new_cookie_user', 'email': 'new_cookie@example.com', 'password': '012345'}
    response = client.post('/api/auth/register', json=body)
    assert response.status_code == 201
    assert set(response.json()) == {'user'}
    assert client.get('/api/auth/me').json()['username'] == body['username']
    assert client.post('/api/auth/register', json=body).status_code == 400


@pytest.mark.parametrize('path', ['/api/auth/me', '/api/sessions', stream_path()])
def test_anonymous_is_401(client, path):
    assert client.get(path).status_code == 401


def test_bearer_and_query_token_no_longer_authenticate(client):
    token = security.create_access_token({'sub': str(USER_A), 'token_version': 0})
    assert client.get('/api/auth/me', headers={'Authorization': 'Bearer ' + token}).status_code == 401
    assert client.get('/api/auth/me', params={'token': token}).status_code == 401
    assert client.post('/api/auth/token', data={'username': 'cookie_user_a', 'password': 'x'}).status_code == 404


@pytest.mark.parametrize('kind', ['invalid', 'expired', 'disabled'])
def test_invalid_cookie_or_disabled_user(client, kind):
    token = 'invalid'
    if kind == 'expired':
        token = security.create_access_token({'sub': str(USER_A), 'token_version': 0}, expires_delta=timedelta(seconds=-1))
    if kind == 'disabled':
        token = security.create_access_token({'sub': str(USER_A), 'token_version': 0})
        with client.app.state.factory() as db:
            db.get(User, USER_A).is_active = False
            db.commit()
    client.cookies.set(AUTH_COOKIE_NAME, token)
    assert client.get('/api/auth/me').status_code == (403 if kind == 'disabled' else 401)


def test_wrong_password_and_disabled_login(client):
    assert client.post('/api/auth/login', json={'username': 'cookie_user_a', 'password': 'wrong'}).status_code == 401
    assert AUTH_COOKIE_NAME not in client.cookies
    with client.app.state.factory() as db:
        db.get(User, USER_A).is_active = False
        db.commit()
    assert login(client).status_code == 403
    assert AUTH_COOKIE_NAME not in client.cookies


def test_session_list_and_owner_access(client):
    login(client)
    response = client.get('/api/sessions')
    assert response.status_code == 200
    assert {row['id'] for row in response.json()} == {str(SESSION_A), str(SESSION_A2)}
    assert client.get(f'/api/sessions/{SESSION_A}').status_code == 200
    assert client.get(f'/api/sessions/{SESSION_B}').status_code == 404
    response = client.post('/api/sessions', json={'title': 'Cookie创建会话'})
    assert response.status_code == 201
    assert client.get(f"/api/sessions/{response.json()['id']}").status_code == 200


@pytest.mark.parametrize('session,task,status', [
    (SESSION_A, TASK_A, 200), (SESSION_B, TASK_B, 404),
    (SESSION_A, TASK_B, 404), (SESSION_A2, TASK_A, 404),
    (SESSION_A, 'missing', 404), ('bad-id', TASK_A, 400),
])
def test_subscription_ownership(client, session, task, status):
    login(client)
    response = client.get(stream_path(session, task))
    assert response.status_code == status
    if status == 200:
        assert 'event: authorized' in response.text
    else:
        assert 'authorized' not in response.text


@pytest.mark.parametrize('kind', ['expired_session', 'wrong_task_owner', 'anonymous_task'])
def test_subscription_rejects_invalid_ownership_data(client, kind):
    login(client)
    if kind == 'anonymous_task':
        from types import SimpleNamespace
        from core.ownership import require_owned_task
        from fastapi import HTTPException
        with client.app.state.factory() as db, pytest.raises(HTTPException):
            require_owned_task(db, session_id=SESSION_A, user_id=USER_A,
                               task=SimpleNamespace(session_id=SESSION_A, user_id=None))
        return
    with client.app.state.factory() as db:
        if kind == 'expired_session':
            db.get(ChatSession, SESSION_A).expires_at = utc_now() - timedelta(seconds=1)
        else:
            db.get(Task, UUID(TASK_A)).user_id = USER_B if kind == 'wrong_task_owner' else None
        db.commit()
    assert client.get(stream_path()).status_code == 404


@pytest.mark.parametrize('origin', ['https://evil.example', 'null', 'https://testserver.evil.example',
                                    'http://testserver', 'https://testserver:444', 'https://testserver@evil.example'])
def test_cross_origin_write_rejected_without_side_effects(client, origin):
    login(client)
    before = len(client.get('/api/sessions').json())
    response = client.post('/api/sessions', json={'title': '不应创建'}, headers={'Origin': origin, 'Referer': ORIGIN + '/'})
    assert response.status_code == 403
    assert len(client.get('/api/sessions').json()) == before
    assert client.post('/api/auth/logout', headers={'Origin': origin}).status_code == 403
    assert client.get('/api/auth/me').status_code == 200


def test_missing_origin_referer_and_null_origin(client):
    login(client)
    client.headers.pop('Origin')
    assert client.post('/api/sessions', json={}).status_code == 403
    assert client.post('/api/sessions', json={}, headers={'Referer': ORIGIN + '/chat'}).status_code == 201
    assert client.post('/api/sessions', json={}, headers={'Referer': 'https://evil.example/chat'}).status_code == 403


def test_login_csrf_and_cors(client):
    response = client.post('/api/auth/login', json={'username': 'cookie_user_a', 'password': 'Cookie-test-password-2026'},
                           headers={'Origin': 'https://evil.example'})
    assert response.status_code == 403
    assert 'set-cookie' not in response.headers
    response = client.options('/api/auth/login', headers={'Origin': 'https://evil.example', 'Access-Control-Request-Method': 'POST'})
    assert response.status_code == 400
    assert 'access-control-allow-origin' not in response.headers


def test_logout_removes_cookie_and_is_idempotent(client):
    login(client)
    response = client.post('/api/auth/logout')
    assert response.status_code == 200
    assert 'Max-Age=0' in response.headers['set-cookie']
    assert AUTH_COOKIE_NAME not in client.cookies
    assert client.get('/api/sessions').status_code == 401
    assert client.post('/api/auth/logout').status_code == 200


def test_explicit_cors_config_and_wildcard_rejected(monkeypatch):
    from core.cookie_auth import allowed_origins
    monkeypatch.setenv('AUTH_ALLOWED_ORIGINS', '*')
    with pytest.raises(ValueError):
        allowed_origins()
    monkeypatch.setenv('AUTH_ALLOWED_ORIGINS', 'https://frontend.example')
    app = create_acceptance_app()
    try:
        with TestClient(app, base_url=ORIGIN) as client:
            response = client.options('/api/auth/login', headers={'Origin': 'https://frontend.example', 'Access-Control-Request-Method': 'POST'})
            assert response.headers['access-control-allow-origin'] == 'https://frontend.example'
            assert response.headers['access-control-allow-credentials'] == 'true'
    finally:
        app.state.engine.dispose()
