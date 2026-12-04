"""真实接口检查新设密码规则、前导零及失败时不撤销凭证。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pytest
from test_Cookie登录与订阅权限 import client, login
from Cookie鉴权验收应用 import User, USER_A, security
from core.cookie_auth import AUTH_COOKIE_NAME

INVALID = ['', '12345', '1234567', '12a456', '１２３４５６', '١٢٣٤٥٦', ' 12345',
           '12345 ', '123456\n', '12.345', 123456, None, '中' * 6]


@pytest.mark.parametrize('value', INVALID, ids=[f'无效输入{i+1}' for i in range(len(INVALID))])
@pytest.mark.parametrize('endpoint', ['register', 'change-password'])
def test_注册与改密拒绝非六位ASCII数字(client, value, endpoint):
    login(client)
    original_cookie = client.cookies.get(AUTH_COOKIE_NAME)
    with client.app.state.factory() as db:
        original = db.get(User, USER_A).hashed_password
        count = db.query(User).count()
    body = {'username': 'numeric_test', 'email': 'numeric@example.com', 'password': value} if endpoint == 'register' else {
        'old_password': 'Cookie-test-password-2026', 'new_password': value,
    }
    response = client.post('/api/auth/' + endpoint, json=body)
    assert response.status_code == 422
    assert 'set-cookie' not in response.headers
    assert client.cookies.get(AUTH_COOKIE_NAME) == original_cookie
    with client.app.state.factory() as db:
        assert db.get(User, USER_A).hashed_password == original
        assert db.get(User, USER_A).token_version == 0
        assert db.query(User).count() == count
    assert client.get('/api/auth/me').status_code == 200


def test_前导零保留且新旧密码相同不撤销凭证(client):
    response = client.post('/api/auth/register', json={'username': 'zero_user', 'email': 'zero@example.com', 'password': '001234'})
    assert response.status_code == 201
    token = client.cookies.get(AUTH_COOKIE_NAME)
    response = client.post('/api/auth/change-password', json={'old_password': '001234', 'new_password': '001234'})
    assert response.status_code == 400
    assert response.json()['detail'] == '新密码不能与当前密码相同'
    assert 'set-cookie' not in response.headers
    assert client.cookies.get(AUTH_COOKIE_NAME) == token
    assert client.get('/api/auth/me').status_code == 200
    assert client.post('/api/auth/change-password', json={'old_password': '001234', 'new_password': '000001'}).status_code == 200
    client.post('/api/auth/logout')
    assert client.post('/api/auth/login', json={'username': 'zero_user', 'password': '1'}).status_code == 401
    assert client.post('/api/auth/login', json={'username': 'zero_user', 'password': '000001'}).status_code == 200


def test_过长当前密码返回正常验证失败(client):
    login(client)
    response = client.post('/api/auth/change-password', json={'old_password': '中' * 1000, 'new_password': '123456'})
    assert response.status_code == 400
    assert client.get('/api/auth/me').status_code == 200
