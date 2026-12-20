# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""用户模型"""
import uuid
from sqlalchemy import true, false, Column, String, Boolean, Integer
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from core.database import Base
from core.time_utils import UTCDateTime, utc_now, db_now


class User(Base):
    """用户模型"""
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    # 数据库保存当前凭证版本；改密码后，鉴权拒绝携带旧版本的 Cookie。
    token_version = Column(Integer, nullable=False, server_default="0")
    is_active = Column(Boolean, server_default=true())
    is_superuser = Column(Boolean, server_default=false())
    created_at = Column(UTCDateTime(), server_default=db_now())
    updated_at = Column(UTCDateTime(), server_default=db_now(), onupdate=utc_now)

    # 关系
    sessions = relationship("ChatSession", back_populates="user", cascade="all, delete-orphan")
    knowledge_bases = relationship("KnowledgeBase", back_populates="user", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="user", cascade="all, delete-orphan")
