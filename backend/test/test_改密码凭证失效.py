"""在隔离数据库中验证改密码、凭证撤销、并发冲突和用户表迁移。"""

import asyncio
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import HTTPException, Response
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from test_Cookie登录与订阅权限 import client, login, stream_path, ORIGIN
from Cookie鉴权验收应用 import security, USER_A, User
from core.cookie_auth import AUTH_COOKIE_NAME
from router import auth_router
from schemas.user import PasswordChange

旧密码 = 'Cookie-test-password-2026'
新密码 = '654321'


def 改密码(client, old=旧密码, new=新密码):
    return client.post('/api/auth/change-password', json={'old_password': old, 'new_password': new})


def 凭证请求(client, token, path='/api/auth/me'):
    # 显式覆盖请求 Cookie，重放改密码前保存的凭证，不使用客户端已更新的 Cookie。
    return client.get(path, headers={'Cookie': f'{AUTH_COOKIE_NAME}={token}'})


def test_改密码使两端旧凭证失效并为当前浏览器换发新凭证(client):
    with TestClient(client.app, base_url=ORIGIN, headers={'Origin': ORIGIN}) as other, \
         TestClient(client.app, base_url=ORIGIN, headers={'Origin': ORIGIN}) as unrelated:
        assert login(client).status_code == 200
        assert login(other).status_code == 200
        assert login(unrelated, 'cookie_user_b').status_code == 200
        old_tokens = [client.cookies.get(AUTH_COOKIE_NAME), other.cookies.get(AUTH_COOKIE_NAME)]
        assert other.get('/api/auth/me').status_code == 200

        response = 改密码(client)
        assert response.status_code == 200
        assert response.json() == {'message': '密码修改成功'}
        assert response.headers['cache-control'] == 'no-store'
        assert all(value in response.headers['set-cookie'] for value in [
            'HttpOnly', 'Secure', 'SameSite=lax', 'Path=/', 'Max-Age=',
        ])
        fresh_token = client.cookies.get(AUTH_COOKIE_NAME)
        assert fresh_token not in old_tokens
        assert security.decode_token(fresh_token).token_version == 1
        assert client.get('/api/auth/me').status_code == 200
        assert client.get(stream_path()).status_code == 200
        assert other.get('/api/auth/me').status_code == 401
        assert unrelated.get('/api/auth/me').status_code == 200

        for token in old_tokens:
            for path in ['/api/auth/me', '/api/sessions', stream_path()]:
                assert 凭证请求(client, token, path).status_code == 401
            with client.app.state.factory() as db:
                assert asyncio.run(auth_router.get_current_user(token=token, db=db)) is None
        assert 改密码(other).status_code == 401
        with client.app.state.factory() as db:
            user = db.get(User, USER_A)
            assert user.token_version == 1
            assert security.verify_password(新密码, user.hashed_password)
            assert not security.verify_password(旧密码, user.hashed_password)

        assert login(other).status_code == 401
        for username in ['cookie_user_a', 'cookie_a@example.com']:
            response = other.post('/api/auth/login', json={'username': username, 'password': 新密码})
            assert response.status_code == 200
            assert security.decode_token(other.cookies.get(AUTH_COOKIE_NAME)).token_version == 1
            assert other.get('/api/auth/me').status_code == 200


def test_连续改密码拒绝每一代旧凭证(client):
    login(client)
    old_tokens = [client.cookies.get(AUTH_COOKIE_NAME)]
    password = 旧密码
    for version in range(1, 4):
        next_password = f'{version:06d}'
        assert 改密码(client, password, next_password).status_code == 200
        token = client.cookies.get(AUTH_COOKIE_NAME)
        assert security.decode_token(token).token_version == version
        assert client.get('/api/auth/me').status_code == 200
        for old_token in old_tokens:
            assert 凭证请求(client, old_token).status_code == 401
        old_tokens.append(token)
        password = next_password


def test_注册凭证同样在改密码后失效(client):
    response = client.post('/api/auth/register', json={
        'username': 'registered_user', 'email': 'registered@example.com', 'password': '012345',
    })
    assert response.status_code == 201
    token = client.cookies.get(AUTH_COOKIE_NAME)
    assert security.decode_token(token).token_version == 0
    assert 改密码(client, old='012345').status_code == 200
    assert 凭证请求(client, token).status_code == 401
    assert client.get('/api/auth/me').json()['username'] == 'registered_user'


@pytest.mark.parametrize('kind,expected', [
    ('旧密码错误', 400), ('新密码过短', 422), ('外站请求', 403), ('未登录', 401),
])
def test_失败改密码不撤销现有登录(client, kind, expected):
    login(client)
    token = client.cookies.get(AUTH_COOKIE_NAME)
    with client.app.state.factory() as db:
        original_hash = db.get(User, USER_A).hashed_password
    body = {'old_password': 旧密码, 'new_password': 新密码}
    headers = {}
    if kind == '旧密码错误':
        body['old_password'] = 'wrong'
    elif kind == '新密码过短':
        body['new_password'] = '123'
    elif kind == '外站请求':
        headers['Origin'] = 'https://evil.example'
    else:
        client.cookies.clear()
    response = client.post('/api/auth/change-password', json=body, headers=headers)
    assert response.status_code == expected
    assert 'set-cookie' not in response.headers
    assert 凭证请求(client, token).status_code == 200
    with client.app.state.factory() as db:
        user = db.get(User, USER_A)
        assert user.token_version == 0
        assert user.hashed_password == original_hash


@pytest.mark.parametrize('claims', [
    {}, {'token_version': None}, {'token_version': '0'}, {'token_version': False},
    {'token_version': True}, {'token_version': 0.0}, {'token_version': -1},
    {'token_version': []}, {'token_version': {}}, {'token_version': 1},
], ids=['缺失版本', '空值', '字符串', '布尔假', '布尔真', '小数', '负数', '列表', '对象', '版本不匹配'])
def test_缺失非法或不匹配版本不得认证(client, claims):
    token = security.create_access_token({'sub': str(USER_A), **claims})
    assert 凭证请求(client, token).status_code == 401
    with client.app.state.factory() as db:
        assert asyncio.run(auth_router.get_current_user(token=token, db=db)) is None


def test_可选鉴权接受当前版本(client):
    login(client)
    for version in [0, 1]:
        if version:
            assert 改密码(client).status_code == 200
        with client.app.state.factory() as db:
            user = asyncio.run(auth_router.get_current_user(token=client.cookies.get(AUTH_COOKIE_NAME), db=db))
            assert user.id == USER_A
            assert user.token_version == version


def test_并发改密码拒绝已经通过鉴权的过时请求(client):
    login(client)
    with client.app.state.factory() as delayed_db:
        # 请求甲已读到旧密码与版本；请求乙先提交成功，再恢复请求甲的执行。
        delayed_user = delayed_db.get(User, USER_A)
        assert delayed_user.token_version == 0
        assert 改密码(client).status_code == 200
        response = Response()
        with pytest.raises(HTTPException) as error:
            asyncio.run(auth_router.change_password(
                PasswordChange(old_password=旧密码, new_password='789012'),
                response=response, current_user=delayed_user, db=delayed_db,
            ))
        assert error.value.status_code == 401
        assert 'set-cookie' not in response.headers
    with client.app.state.factory() as db:
        user = db.get(User, USER_A)
        assert user.token_version == 1
        assert security.verify_password(新密码, user.hashed_password)
    assert client.get('/api/auth/me').status_code == 200


@pytest.mark.parametrize('failure', ['数据库提交失败', '凭证签发失败'])
def test_服务异常不保存新密码或签发可用凭证(client, monkeypatch, failure):
    login(client)
    old_token = client.cookies.get(AUTH_COOKIE_NAME)
    with client.app.state.factory() as db:
        original_hash = db.get(User, USER_A).hashed_password

    def fail(*args, **kwargs):
        raise RuntimeError('验收注入失败')

    with monkeypatch.context() as patch:
        if failure == '数据库提交失败':
            patch.setattr(client.app.state.factory.class_, 'commit', fail)
        else:
            patch.setattr(auth_router, 'create_access_token', fail)
        with TestClient(client.app, base_url=ORIGIN, raise_server_exceptions=False) as failing:
            response = failing.post('/api/auth/change-password',
                json={'old_password': 旧密码, 'new_password': 新密码},
                headers={'Origin': ORIGIN, 'Cookie': f'{AUTH_COOKIE_NAME}={old_token}'})
        assert response.status_code == 500
        assert 'set-cookie' not in response.headers

    with client.app.state.factory() as db:
        user = db.get(User, USER_A)
        assert user.token_version == 0
        assert user.hashed_password == original_hash
    assert 凭证请求(client, old_token).status_code == 200
    assert login(client).status_code == 200


def 加载迁移(connection):
    path = Path(__file__).resolve().parents[1] / 'alembic/versions/20261202_0015_改密码凭证失效.py'
    spec = importlib.util.spec_from_file_location('改密码凭证迁移', path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    migration.op = Operations(MigrationContext.configure(connection))
    return migration


def test_迁移回填存量用户并设置新用户默认值及非空约束(tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path / "凭证迁移.sqlite"}')
    try:
        with engine.begin() as connection:
            connection.execute(text('CREATE TABLE users (id INTEGER PRIMARY KEY, hashed_password VARCHAR(255) NOT NULL)'))
            connection.execute(text("INSERT INTO users VALUES (1, '原密码哈希')"))
            migration = 加载迁移(connection)
            migration.upgrade()
        # 用新连接确认迁移提交后仍能读取存量用户的版本与密码。
        with engine.begin() as connection:
            assert connection.execute(text('SELECT hashed_password, token_version FROM users WHERE id=1')).one() == ('原密码哈希', 0)
            connection.execute(text("INSERT INTO users (id, hashed_password) VALUES (2, '新用户哈希')"))
            assert connection.execute(text('SELECT token_version FROM users WHERE id=2')).scalar_one() == 0
            with pytest.raises(IntegrityError):
                connection.execute(text("INSERT INTO users VALUES (3, '拒绝空版本', NULL)"))
            migration = 加载迁移(connection)
            migration.downgrade()
            assert 'token_version' not in {column['name'] for column in inspect(connection).get_columns('users')}
            assert connection.execute(text('SELECT hashed_password FROM users WHERE id=1')).scalar_one() == '原密码哈希'
    finally:
        engine.dispose()


def test_迁移识别空库流程已创建的当前用户表且不重置版本(client):
    with client.app.state.engine.begin() as connection:
        connection.execute(text('UPDATE users SET token_version=7'))
        migration = 加载迁移(connection)
        migration.upgrade()
        assert set(connection.execute(text('SELECT token_version FROM users')).scalars()) == {7}
