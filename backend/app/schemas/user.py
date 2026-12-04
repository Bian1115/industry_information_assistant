# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""用户相关 Schema"""
from datetime import datetime
from typing import Annotated, Optional
from pydantic import BaseModel, EmailStr, Field, StringConstraints
from uuid import UUID

# 字符串保留前导零；只允许 ASCII 数字，拒绝数值类型、全角数字和空白。
NewPassword = Annotated[str, StringConstraints(
    strict=True, min_length=6, max_length=6, pattern=r"^[0-9]{6}$",
)]


class UserBase(BaseModel):
    """用户基础 Schema"""
    username: str = Field(..., min_length=3, max_length=50, description="用户名")
    email: EmailStr = Field(..., description="邮箱")


class UserCreate(UserBase):
    """用户注册 Schema"""
    password: NewPassword = Field(..., description="6位数字密码（0–9）")


class UserLogin(BaseModel):
    """用户登录 Schema"""
    username: str = Field(..., description="用户名或邮箱")
    password: str = Field(..., description="密码")


class UserResponse(UserBase):
    """用户响应 Schema"""
    id: UUID
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class UserInDB(UserResponse):
    """数据库中的用户"""
    hashed_password: str
    is_superuser: bool
    updated_at: datetime


class AuthResponse(BaseModel):
    """登录凭证仅通过 HttpOnly Cookie 下发，响应体只返回用户资料。"""
    user: UserResponse


class PasswordChange(BaseModel):
    """修改密码 Schema"""
    old_password: str = Field(..., description="旧密码")
    new_password: NewPassword = Field(..., description="6位数字新密码（0–9）")
