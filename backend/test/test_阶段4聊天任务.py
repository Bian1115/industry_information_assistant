"""异步聊天取消、双字段输出和每片事件；不调用真实模型。"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest
from service.chat_service import ChatService
from service import 聊天任务执行 as chat
from service.任务执行上下文 import bind_execution
from 阶段4测试数据 import claimed


def service_and_client(monkeypatch, stream):
    service=ChatService.__new__(ChatService)
    service.openai_api_key='test';service.openai_base_url='https://example.invalid';service.openai_model='test'
    client=Mock();client.close=AsyncMock();client.chat.completions.create=AsyncMock(return_value=stream)
    monkeypatch.setattr('service.chat_service.create_async_openai_client',lambda **k:client)
    return service,client


@pytest.mark.asyncio
async def test_both_fields_in_one_chunk_survive_and_clients_close(monkeypatch):
    class Stream:
        close=AsyncMock()
        async def __aiter__(self):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='正文',reasoning_content='思考'))])
    stream=Stream();service,client=service_and_client(monkeypatch,stream)
    chunks=[c async for c in service.generate_chunks('问题',[])]
    assert chunks==[{'item_type':'answer','content':'正文'},{'item_type':'thinking','content':'思考'}]
    stream.close.assert_awaited_once();client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('where',['request','stream'])
async def test_cancel_no_output_request_is_closed(monkeypatch,where):
    waiting=asyncio.Event(); exited=asyncio.Event()
    class Stream:
        close=AsyncMock()
        async def __aiter__(self):
            waiting.set()
            try: await asyncio.Event().wait()
            finally: exited.set()
            yield
    stream=Stream();service,client=service_and_client(monkeypatch,stream)
    if where=='request':
        async def request(**kwargs):
            waiting.set()
            try: await asyncio.Event().wait()
            finally: exited.set()
        client.chat.completions.create=request
    async def consume():return [c async for c in service.generate_chunks('问题',[])]
    task=asyncio.create_task(consume());await waiting.wait();task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert exited.is_set();client.close.assert_awaited_once()
    if where=='stream':stream.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_each_delta_persists_separately_and_attempt_isolated(monkeypatch):
    task,execution=claimed(task_type='chat',attempt=2)
    events=[]
    async def chunks(*a):
        for kind,text in [('answer','相同'),('answer','相同'),('thinking','想')]:
            yield {'item_type':kind,'content':text}
    monkeypatch.setattr(chat,'get_services',lambda:{'chat_service':SimpleNamespace(generate_chunks=chunks)})
    monkeypatch.setattr(chat,'_documents',lambda *a:[])
    recorder=SimpleNamespace(record=lambda event,intent:events.append((event,intent)))
    monkeypatch.setattr(chat,'ResearchEventRecorder',lambda **k:recorder)
    deliver=Mock();monkeypatch.setattr(chat,'commit_chat_result',deliver)
    with bind_execution(execution):await chat.execute_chat_task(task,execution)
    deltas=[e for e,i in events if e['type']=='content_delta']
    assert len(deltas)==3 and len({i for e,i in events})==5
    assert all(e['attempt']==2 and ':attempt:2:' in e['item_id'] for e in deltas)
    assert deliver.call_args.args[3:5]==('相同相同','想')


@pytest.mark.parametrize('cancel_first',[False,True])
def test_cancel_and_delivery_share_task_lock(submission,cancel_first):
    from test_阶段4后台执行器 import worker
    from service.任务提交服务 import submit_task, request_task_cancel
    from service.research_events import ResearchEventRecorder, finish_task
    from service.research_control import ResearchCancelledError
    from service.任务执行上下文 import TaskExecution
    from models import Task,ChatMessage,TaskEvent
    from sqlalchemy import select
    from uuid import UUID,uuid4
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    task=worker.claim_next_task('chat','测试进程-1');execution=TaskExecution(task.lease,task.attempt)
    recorder=ResearchEventRecorder(task_id=task.id,session_id=str(sid),user_id=str(uid),lease=task.lease)
    if cancel_first:
        request_task_cancel(uid,sid,task.id)
        with pytest.raises(ResearchCancelledError):chat.commit_chat_result(task,execution,recorder,'回答','思考',[])
        finish_task(task.lease,reason='已取消',error_code='cancelled')
    else:
        event=chat.commit_chat_result(task,execution,recorder,'回答','思考',[])
        assert event.event_type=='task_completed'
        assert chat.commit_chat_result(task,execution,recorder,'回答','思考',[]).seq==event.seq
        assert request_task_cancel(uid,sid,task.id)['status']=='completed'
    with factory() as db:
        row=db.get(Task,UUID(task.id));assert row.status==('cancelled' if cancel_first else 'completed')
        answers=db.scalars(select(ChatMessage).where(ChatMessage.task_id==row.id,ChatMessage.role=='assistant')).all()
        assert len(answers)==(0 if cancel_first else 1)
        events=db.scalars(select(TaskEvent).where(TaskEvent.task_id==row.id).order_by(TaskEvent.seq)).all()
        assert [e.seq for e in events]==list(range(1,len(events)+1))
        assert sum(e.event_type in {'task_completed','task_failed'} for e in events)==1


# PostgreSQL夹具只在明确开启隔离连接时运行。
from test_空库基线迁移 import migrated_database
from test_阶段4任务提交 import submission
