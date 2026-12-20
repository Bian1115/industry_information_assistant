# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

"""知识库相关模型"""
import uuid
from sqlalchemy import CheckConstraint, Column, String, Text, ForeignKey, Integer, BigInteger
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from core.database import Base
from core.time_utils import UTCDateTime, utc_now, db_now


class KnowledgeBase(Base):
    """知识库模型"""
    __tablename__ = "knowledge_bases"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"))
    name = Column(String(255), nullable=False)
    description = Column(Text)
    document_count = Column(Integer, server_default="0")
    created_at = Column(UTCDateTime(), server_default=db_now())
    updated_at = Column(UTCDateTime(), server_default=db_now(), onupdate=utc_now)

    # 关系
    user = relationship("User", back_populates="knowledge_bases")
    documents = relationship("Document", back_populates="knowledge_base", cascade="all, delete-orphan")


class Document(Base):
    """文档模型"""
    __tablename__ = "documents"

    __table_args__ = (CheckConstraint("status IN ('pending', 'processing', 'completed', 'failed')", name="ck_documents_status"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    knowledge_base_id = Column(UUID(as_uuid=True), ForeignKey("knowledge_bases.id", ondelete="CASCADE"))
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"))
    filename = Column(String(255), nullable=False)
    file_type = Column(String(50))
    file_size = Column(BigInteger)
    file_path = Column(String(500))
    status = Column(String(50))  # pending, processing, completed, failed
    chunk_count = Column(Integer, server_default="0")
    error_message = Column(Text)
    created_at = Column(UTCDateTime(), server_default=db_now())
    updated_at = Column(UTCDateTime(), server_default=db_now(), onupdate=utc_now)

    # 关系
    knowledge_base = relationship("KnowledgeBase", back_populates="documents")
    user = relationship("User", back_populates="documents")
