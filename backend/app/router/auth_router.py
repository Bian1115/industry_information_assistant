# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""用户认证路由"""
from typing import Optional
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Response, Security, status
from fastapi.security import APIKeyCookie
from sqlalchemy.orm import Session

from core.database import get_db
from core.cookie_auth import AUTH_COOKIE_NAME, set_login_cookie, clear_login_cookie
from core.security import (
    verify_password,
    get_password_hash,
    create_access_token,
    decode_token,
)
from models.user import User
from schemas.user import (
    UserCreate,
    UserLogin,
    UserResponse,
    AuthResponse,
    PasswordChange,
)

router = APIRouter(prefix="/auth", tags=["认证"])

cookie_scheme = APIKeyCookie(name=AUTH_COOKIE_NAME, auto_error=False)


def get_user_by_username(db: Session, username: str) -> Optional[User]:
    """根据用户名获取用户"""
    return db.query(User).filter(User.username == username).first()


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """根据邮箱获取用户"""
    return db.query(User).filter(User.email == email).first()


def get_user_by_id(db: Session, user_id: str) -> Optional[User]:
    """根据 ID 获取用户"""
    try:
        owner_id = UUID(str(user_id))
    except (ValueError, TypeError, AttributeError):
        return None
    return db.query(User).filter(User.id == owner_id).first()


def authenticate_user(db: Session, username: str, password: str) -> Optional[User]:
    """验证用户"""
    # 支持用户名或邮箱登录
    user = get_user_by_username(db, username)
    if not user:
        user = get_user_by_email(db, username)
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


async def get_current_user(
    token: Optional[str] = Security(cookie_scheme),
    db: Session = Depends(get_db)
) -> Optional[User]:
    """获取当前用户（可选认证）"""
    if not token:
        return None

    token_data = decode_token(token)
    if token_data is None:
        return None

    user = get_user_by_id(db, token_data.user_id)
    if user is None or user.token_version != token_data.token_version or not user.is_active:
        return None

    return user


async def get_current_user_required(
    token: Optional[str] = Security(cookie_scheme),
    db: Session = Depends(get_db)
) -> User:
    """获取当前用户（必须认证）"""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无法验证凭据",
    )

    if not token:
        raise credentials_exception

    token_data = decode_token(token)
    if token_data is None:
        raise credentials_exception

    user = get_user_by_id(db, token_data.user_id)
    if user is None or user.token_version != token_data.token_version:
        raise credentials_exception

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="用户已被禁用"
        )

    return user


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(
    user_data: UserCreate,
    response: Response,
    db: Session = Depends(get_db)
):
    """用户注册"""
    # 检查用户名是否已存在
    if get_user_by_username(db, user_data.username):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="用户名已被注册"
        )

    # 检查邮箱是否已存在
    if get_user_by_email(db, user_data.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="邮箱已被注册"
        )

    # 创建用户
    user = User(
        username=user_data.username,
        email=user_data.email,
        hashed_password=get_password_hash(user_data.password)
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    # 生成 Token
    access_token = create_access_token(
        data={"sub": str(user.id), "username": user.username, "token_version": user.token_version}
    )

    set_login_cookie(response, access_token)
    return AuthResponse(user=UserResponse.model_validate(user))


@router.post("/login", response_model=AuthResponse)
async def login(
    user_data: UserLogin,
    response: Response,
    db: Session = Depends(get_db)
):
    """用户登录"""
    user = authenticate_user(db, user_data.username, user_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="用户已被禁用"
        )

    access_token = create_access_token(
        data={"sub": str(user.id), "username": user.username, "token_version": user.token_version}
    )

    set_login_cookie(response, access_token)
    return AuthResponse(user=UserResponse.model_validate(user))


@router.get("/me", response_model=UserResponse)
async def get_me(response: Response, current_user: User = Depends(get_current_user_required)):
    """获取当前用户信息"""
    response.headers["Cache-Control"] = "no-store"
    return UserResponse.model_validate(current_user)


@router.post("/change-password")
async def change_password(
    password_data: PasswordChange,
    response: Response,
    current_user: User = Depends(get_current_user_required),
    db: Session = Depends(get_db)
):
    """修改密码"""
    if not verify_password(password_data.old_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="旧密码错误"
        )

    if password_data.new_password == password_data.old_password:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="新密码不能与当前密码相同")

    new_hash = get_password_hash(password_data.new_password)
    new_version = current_user.token_version + 1
    access_token = create_access_token(data={
        "sub": str(current_user.id), "username": current_user.username,
        "token_version": new_version,
    })
    # 数据库仅允许仍持有当前版本的请求同时更新密码和版本。
    # 若另一请求已完成改密码，本请求不能覆盖它的新密码，也不能获得有效 Cookie。
    updated = db.query(User).filter(
        User.id == current_user.id,
        User.token_version == current_user.token_version,
    ).update({
        User.hashed_password: new_hash,
        User.token_version: User.token_version + 1,
    }, synchronize_session=False)
    if updated != 1:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="登录凭证已失效，请重新登录")

    # commit 成功后数据库才持久保存新密码与版本；随后让浏览器替换旧 Cookie。
    db.commit()
    set_login_cookie(response, access_token)

    return {"message": "密码修改成功"}


@router.post("/logout")
async def logout(response: Response):
    """清除浏览器凭证；过期登录也能退出，写请求来源仍由中间件检查。"""
    clear_login_cookie(response)
    return {"message": "登出成功"}
