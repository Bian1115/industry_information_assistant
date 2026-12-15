"""聊天执行：私有检索、异步生成、逐片事件和同事务交付。"""
import asyncio
import hashlib
import logging
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid5
from fastapi import HTTPException
from sqlalchemy.orm import Session
from core.ownership import owned_documents
from models.knowledge import KnowledgeBase
from models.user import User
from service import ChatService, DocumentService, ServiceConfig, WebSearchService
from service.retrieval_service import hybrid_retrieve
from service.research_events import ResearchEventRecorder, lock_task, task_event, validate_task_lease
from service.任务执行上下文 import database_work
from service.任务提交服务 import validated_input
from service.research_control import ResearchCancelledError
from core.time_utils import utc_now

logger = logging.getLogger(__name__)

def get_services() -> Dict[str, Any]:
    config = ServiceConfig.get_api_config()
    document_service = DocumentService(
        base_url=config["base_url"],
        api_key=config["api_key"],
    )
    web_service = WebSearchService(api_key=config.get("bochaai_api_key"))
    return {
        "chat_service": ChatService(document_service, web_service),
        "default_dataset_id": config["default_dataset_id"],
    }


def retrieve_from_user_knowledge_bases(
    db: Session,
    user: User,
    question: str,
    kb_ids: Optional[List[str]] = None,
    top_k_per_kb: Optional[int] = None,
) -> List[Dict[str, Any]]:
    query = db.query(KnowledgeBase).filter(KnowledgeBase.user_id == user.id)
    if kb_ids:
        try:
            query = query.filter(KnowledgeBase.id.in_([UUID(value) for value in kb_ids]))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="kb_ids 包含无效 UUID") from exc

    documents: List[Dict[str, Any]] = []
    for knowledge_base in query.all():
        # 私有集合内的遗留或错误归属切片也不能进入用户上下文。
        allowed_ids = {
            hashlib.md5(document.filename.encode()).hexdigest()
            for document in owned_documents(db, knowledge_base.id, user.id).all()
        }
        if not allowed_ids:
            continue
        try:
            hits = hybrid_retrieve(
                kb_id=str(knowledge_base.id),
                question=question,
                top_k=top_k_per_kb,
                allow_benchmark=False,
            )
        except Exception as exc:
            logger.error("检索知识库 '%s' 失败: %s", knowledge_base.name, exc)
            continue

        for item in hits:
            if item.get("document_id") not in allowed_ids:
                continue
            documents.append({
                "id": len(documents) + 1,
                "content": item["content_with_weight"],
                "content_with_weight": item["content_with_weight"],
                "source": "knowledge",
                "title": item.get("document_name"),
                "document_id": item.get("document_id"),
                "document_name": item.get("document_name"),
                "kb_name": knowledge_base.name,
                "chunk_id": item.get("chunk_id"),
                "rrf_score": item.get("rrf_score", 0.0),
                "weight": item.get("rrf_score", item.get("score", 0.0)),
            })
    return documents



def _documents(task, payload, service):
    from core.database import SessionLocal
    with SessionLocal() as db:
        user = db.get(User, UUID(task.user_id))
        if user is None:
            raise LookupError('任务用户已不存在')
        documents = retrieve_from_user_knowledge_bases(db, user, payload['question'], payload.get('kb_ids')) if payload.get('search_knowledge', True) else []
    if payload.get('search_web', True):
        documents += service.retrieve_from_web(payload['question'])
    return service.rerank_documents(payload['question'], documents)


def _item(task, kind, event_type, **payload):
    return {'type': event_type, 'attempt': task.attempt, 'item_type': kind,
            'item_id': f'chat:{task.id}:attempt:{task.attempt}:{kind}',
            'parent_item_id': f'task:{task.id}', 'payload': {**payload, 'task_attempt': task.attempt}}


def commit_chat_result(task, execution, recorder, answer, thinking, documents):
    from models.task import TaskEvent
    from service.conversation_service import get_conversation_service
    intent = str(uuid5(UUID(task.id), f'task_completed:{task.attempt}'))
    from core.database import SessionLocal
    with SessionLocal() as db:
        row = lock_task(db, task.id)
        if row is None:
            raise LookupError('任务已被删除')
        saved = db.query(TaskEvent).filter(TaskEvent.task_id == row.id, TaskEvent.intent_id == UUID(intent)).one_or_none()
        if saved:
            if saved.payload.get('answer') != answer or saved.payload.get('thinking') != thinking:
                raise ValueError('重复交付内容不同')
            return recorder._from_row(saved)
        validate_task_lease(db, row, task.lease)
        execution.check()
        if row.cancel_requested_at is not None:
            raise ResearchCancelledError('已取消')
        if not answer.strip():
            raise ValueError('模型没有生成正文')
        message = get_conversation_service().stage_assistant_message(db, session_id=task.session_id,
            user_id=task.user_id, turn_id=task.turn_id, content=answer, thinking=thinking or None,
            references_data={'references': documents}, task_id=task.id)
        if str(message.task_id) != task.id or message.content != answer:
            raise ValueError('本轮已存在不同的回答')
        for kind, content in [('answer', answer), ('thinking', thinking)]:
            recorder.record_in_session(db, _item(task, kind, 'content_completed', content=content),
                str(uuid5(UUID(task.id), f'content_completed:{task.attempt}:{kind}')))
        envelope = recorder.record_in_session(db, task_event(task.id, task.attempt, 'task_completed',
            answer=answer, thinking=thinking, references=documents, message_id=str(message.id)), intent)
        validate_task_lease(db, row, task.lease)
        execution.check()
        row.status = 'completed'
        row.finished_at = row.updated_at = utc_now()
        row.owner_id = row.lease_until = None
        db.commit()
        return envelope


async def execute_chat_task(task, execution):
    from service.eval.tracer import trace_context, drain_execution
    payload = validated_input('chat', task.input_payload)
    service = get_services()['chat_service']
    await execution.refresh()
    documents = await database_work(_documents, task, payload, service)
    await execution.refresh()
    recorder = ResearchEventRecorder(task_id=task.id, session_id=task.session_id,
        user_id=task.user_id, turn_id=task.turn_id, lease=task.lease)
    for kind in ('answer', 'thinking'):
        await database_work(recorder.record, _item(task, kind, 'item_started'),
                            str(uuid5(UUID(task.id), f'item_started:{task.attempt}:{kind}')))
    contents = {'answer': [], 'thinking': []}
    with trace_context(session_id=task.session_id, user_id=task.user_id, task_id=task.id, query=payload['question']):
        stream = service.generate_chunks(payload['question'], documents, payload['history'], task.user_id)
        try:
            index = 0
            async for chunk in stream:
                await execution.refresh()
                kind, content = chunk['item_type'], chunk['content']
                index += 1
                await database_work(recorder.record, _item(task, kind, 'content_delta', content=content),
                    str(uuid5(UUID(task.id), f'delta:{task.attempt}:{index}')))
                contents[kind].append(content)
                execution.check()
        finally:
            await stream.aclose()
        await drain_execution(execution)
    await execution.refresh()
    return await database_work(commit_chat_result, task, execution, recorder,
        ''.join(contents['answer']), ''.join(contents['thinking']), documents)
