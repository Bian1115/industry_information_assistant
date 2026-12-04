"""HTTP 私有资源的归属查询；资源 ID 只定位，登录用户决定访问范围。"""

from uuid import UUID

from fastapi import HTTPException

from core.time_utils import utc_now
from models.chat import ChatSession
from models.knowledge import Document, KnowledgeBase


def resource_uuid(value, label="资源"):
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(400, f"无效的{label}ID格式") from exc


def require_owned_session(db, session_id, user_id):
    session = db.query(ChatSession).filter(
        ChatSession.id == resource_uuid(session_id, "会话"),
        ChatSession.user_id == resource_uuid(user_id, "用户"),
        ChatSession.expires_at > utc_now(),
    ).first()
    if session is None:
        raise HTTPException(404, "会话不存在")
    return session


def require_owned_task(db, *, session_id, user_id, task):
    """校验数据库查得的任务及 URL 会话；后续订阅接口在发送任何事件前调用。

    task 由调用方按 URL 中的任务编号从数据库读取，必须包含 session_id、user_id。
    本函数不创建任务表，也不启动任务；步骤 2 的任务模型可直接使用此检查。
    """
    session = require_owned_session(db, session_id, user_id)
    if task is None or str(task.session_id) != str(session.id) or str(task.user_id) != str(session.user_id):
        raise HTTPException(404, "任务不存在")
    return task


def require_owned_knowledge_base(db, kb_id, user_id):
    kb = db.query(KnowledgeBase).filter(
        KnowledgeBase.id == resource_uuid(kb_id, "知识库"),
        KnowledgeBase.user_id == resource_uuid(user_id, "用户"),
    ).first()
    if kb is None:
        raise HTTPException(404, "知识库不存在")
    return kb


def owned_documents(db, kb_id, user_id):
    owner = resource_uuid(user_id, "用户")
    return db.query(Document).join(KnowledgeBase).filter(
        Document.knowledge_base_id == resource_uuid(kb_id, "知识库"),
        Document.user_id == owner,
        KnowledgeBase.user_id == owner,
    )
