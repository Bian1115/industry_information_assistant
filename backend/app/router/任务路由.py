"""任务接口：提交、查询、订阅、取消，以及研究工作台的只读状态。

接口只写任务和取消请求、读事件；执行由后台执行器负责，与连接无关。
"""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.orm import Session

from core.database import get_db
from core.ownership import resource_uuid
from router.auth_router import get_current_user_required
from service.conversation_service import ConversationNotFoundError
from service.session_task_service import SessionTaskBudgetExceeded
from service import 任务提交服务 as tasks
from service.任务事件订阅 import event_stream, parse_start
from service.任务执行上下文 import database_work

router = APIRouter(prefix="/sessions/{session_id}/tasks", tags=["任务"])
TURN_CONFLICT = 'turn_id 已用于另一条用户消息'


class SubmitTaskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_type: Literal['chat', 'research']
    turn_id: UUID
    input: Dict[str, Any]


def _ids(session_id, task_id=None):
    sid = resource_uuid(session_id, "会话")
    return (sid, resource_uuid(task_id, "任务")) if task_id is not None else sid


@router.post("")
async def submit(session_id: str, body: SubmitTaskBody, response: Response,
                 user=Depends(get_current_user_required)):
    sid = _ids(session_id)
    try:
        result = await tasks.submit_task(str(user.id), sid, body.turn_id, body.task_type, body.input)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    except SessionTaskBudgetExceeded as exc:
        raise HTTPException(429, str(exc)) from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(404, "会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(409 if TURN_CONFLICT in str(exc) else 422, str(exc)) from exc
    if result.get('kind') == 'task' and result.get('created'):
        response.status_code = status.HTTP_201_CREATED
    return result


@router.get("/{task_id}")
async def get_task(session_id: str, task_id: str, user=Depends(get_current_user_required)):
    sid, tid = _ids(session_id, task_id)
    return await database_work(tasks.read_task, str(user.id), sid, tid)


@router.post("/{task_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
async def cancel(session_id: str, task_id: str, user=Depends(get_current_user_required)):
    sid, tid = _ids(session_id, task_id)
    return await database_work(tasks.request_task_cancel, str(user.id), sid, tid)


@router.get("/{task_id}/stream")
async def stream(session_id: str, task_id: str, request: Request,
                 after_seq: Optional[str] = Query(None),
                 user=Depends(get_current_user_required), db: Session = Depends(get_db)):
    sid, tid = _ids(session_id, task_id)
    user_id = str(user.id)
    # 登录依赖的数据库会话要到响应结束才退出；长连接期间不能占着连接。
    db.close()
    info = await database_work(tasks.read_task, user_id, sid, tid)
    try:
        start = parse_start(request.headers.get('last-event-id'), after_seq, info['last_seq'])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return StreamingResponse(
        event_stream(user_id, sid, tid, start, request.is_disconnected),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@router.get("/{task_id}/research-state")
async def research_state(session_id: str, task_id: str, request: Request,
                         user=Depends(get_current_user_required)):
    """研究工作台的来源、事实、检索记录和导出所需的检查点资料；只读。"""
    sid, tid = _ids(session_id, task_id)
    try:
        state = await tasks.read_state(str(user.id), sid, tid, request.app.state.research_checkpointer)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {'state': state}
