"""真实PG的服务提交、自动接管与原子交付。"""
import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4
from sqlalchemy import select
from models import Task, ChatMessage
from test_阶段4任务提交 import submission
from test_空库基线迁移 import migrated_database
from service.任务提交服务 import submit_task
from service.任务执行器 import claim_next_task
from service.research_events import release_task_lease, ResearchEventRecorder
from service.deep_research_v2.delivery import make_commit_result


def test_submit_takeover_and_delivery(submission):
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'research',{'query':'问题'}))
    first=claim_next_task('research','测试进程-1')
    assert first.id==result['task_id'] and first.attempt==1
    assert release_task_lease(first.lease)
    second=claim_next_task('research','测试进程-2')
    assert second.id==first.id and second.attempt==2 and second.lease.fencing_token==2
    recorder=ResearchEventRecorder(task_id=second.id,session_id=str(sid),user_id=str(uid),lease=second.lease)
    commit=make_commit_result(recorder=recorder,lease=second.lease,task_id=second.id,
        session_id=str(sid),user_id=str(uid),turn_id=second.turn_id,session_factory=factory)
    event=commit(SimpleNamespace(config={'configurable':{'checkpoint_id':'验收终态'}},
        values={'research':{'status':'completed','final_report':'验收报告'}}))
    assert event.attempt==2
    with factory() as db:
        task=db.get(Task,UUID(second.id)); assert task.status=='completed' and task.lease_until is None
        assert db.scalar(select(ChatMessage).where(ChatMessage.task_id==task.id,ChatMessage.role=='assistant')).content=='验收报告'
