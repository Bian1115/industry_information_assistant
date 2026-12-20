"""本地调度机制与真实 PostgreSQL 领取/终态事务。"""
import asyncio
import os
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4
import pytest
from sqlalchemy import select
from service import 任务执行器 as worker
from service.任务执行上下文 import bind_execution
from service.research_events import TaskLeaseLost, release_task_lease, finish_task
from service.research_events import task_event
from service.config import ServiceConfig
from 阶段4测试数据 import claimed
from test_空库基线迁移 import migrated_database
from test_阶段4任务提交 import submission
from models import Task, TaskEvent
from service.任务提交服务 import submit_task


@pytest.mark.parametrize('key',['TASK_MAX_INTERRUPTIONS','TASK_MAX_CONCURRENT_CHAT','TASK_MAX_CONCURRENT_RESEARCH'])
@pytest.mark.parametrize('value',['0','-1','x','1.5'])
def test_config_rejects_invalid(monkeypatch,key,value):
    monkeypatch.setenv(key,value)
    with pytest.raises(ValueError):ServiceConfig.get_task_config()


@pytest.mark.asyncio
async def test_fixed_owner_and_separate_slots(monkeypatch):
    queues={kind:[claimed(task_type=kind) for _ in range(count)] for kind,count in [('chat',7),('research',3)]}
    inflight={'chat':0,'research':0};maximum=dict(inflight)
    gate=asyncio.Event(); reached=asyncio.Event()
    def claim(kind,owner,**kwargs):
        assert owner==f'{socket.gethostname()}-{os.getpid()}'
        return queues[kind].pop(0)[0] if queues[kind] else None
    async def run(self,task,execution):
        kind=task.task_type;inflight[kind]+=1;maximum[kind]=max(maximum[kind],inflight[kind])
        if inflight=={'chat':5,'research':2}:reached.set()
        try:await gate.wait()
        finally:inflight[kind]-=1
    monkeypatch.setattr(worker,'_check_schema',lambda:None)
    monkeypatch.setattr(worker,'claim_next_task',claim)
    monkeypatch.setattr(worker.TaskExecutor,'run_claimed_task',run)
    executor=worker.TaskExecutor(None);await executor.start()
    try:
        await asyncio.wait_for(reached.wait(),3)
        assert len(queues['research'])==1 and len(queues['chat'])==2
        gate.set()
        await asyncio.sleep(.1)
    finally:await executor.stop()
    assert maximum=={'chat':5,'research':2} and inflight=={'chat':0,'research':0}


@pytest.mark.asyncio
async def test_long_owner_fails_start(monkeypatch):
    monkeypatch.setattr(worker.socket,'gethostname',lambda:'x'*65)
    with pytest.raises(ValueError):await worker.TaskExecutor(None).start()


@pytest.mark.asyncio
@pytest.mark.parametrize('reason',['lost','cancelled','shutdown'])
async def test_stop_reaps_request_and_respects_write_permissions(monkeypatch,reason):
    task,execution=claimed(task_type='chat')
    started=asyncio.Event();closed=asyncio.Event()
    async def handler(*args):
        started.set()
        try:await asyncio.Event().wait()
        finally:closed.set()
    executor=worker.TaskExecutor(None,handlers={'chat':handler})
    failure=Mock();release=Mock()
    monkeypatch.setattr(worker,'finish_task',failure);monkeypatch.setattr(worker,'release_task_lease',release)
    work=asyncio.create_task(executor.run_claimed_task(task,execution));await started.wait()
    execution.stop(reason);work.cancel();await work
    assert closed.is_set()
    assert failure.call_count==(1 if reason=='cancelled' else 0)
    assert release.call_count==(1 if reason=='shutdown' else 0)


def test_normal_shutdown_does_not_consume_interruptions(submission):
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    for n in range(3):
        task=worker.claim_next_task('chat','测试进程-1')
        assert task.attempt==n+1
        assert release_task_lease(task.lease)
        with factory() as db:
            row=db.get(Task,UUID(result['task_id']))
            assert row.status=='queued' and row.owner_id is None and row.lease_until is None
            assert row.interrupted_count==0
    fourth=worker.claim_next_task('chat','测试进程-2')
    assert fourth.attempt==4
    handler=AsyncMock()
    execution=worker.TaskExecution(fourth.lease,fourth.attempt)
    asyncio.run(worker.TaskExecutor(None,handlers={'chat':handler}).run_claimed_task(fourth,execution))
    handler.assert_awaited_once()
    # 清理当前测试任务，防止同一模块后续领取到它。
    finish_task(fourth.lease,reason='测试完成',error_code='test')


def test_three_unexpected_interruptions_fail_fourth_claim_atomically(submission):
    from datetime import timedelta
    from core.time_utils import utc_now
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    for n in range(3):
        task=worker.claim_next_task('chat','测试进程-1')
        assert task.attempt==n+1
        with factory.begin() as db:
            row=db.get(Task,UUID(task.id))
            assert row.interrupted_count==n
            row.lease_until=utc_now()-timedelta(seconds=1)
    from sqlalchemy import event
    engine=factory.kw['bind']
    def reject(conn,cursor,statement,*args):
        if statement.startswith('INSERT INTO task_events'):raise RuntimeError('中断上限事件写入故障')
    event.listen(engine,'before_cursor_execute',reject)
    try:
        with pytest.raises(RuntimeError):worker.claim_next_task('chat','测试进程-2')
    finally:event.remove(engine,'before_cursor_execute',reject)
    with factory() as db:
        row=db.get(Task,UUID(result['task_id']))
        assert (row.status,row.attempt,row.fencing_token,row.interrupted_count)==('running',3,3,2)
    assert worker.claim_next_task('chat','测试进程-2') is None
    with factory() as db:
        row=db.get(Task,UUID(result['task_id']))
        assert row.status=='failed' and row.attempt==4 and row.fencing_token==4
        assert row.interrupted_count==3
        event=db.scalar(select(TaskEvent).where(TaskEvent.task_id==row.id))
        assert event.event_type=='task_failed' and event.payload['reason']=='多次中断'
        assert event.attempt==4 and event.payload['error_code']=='max_interruptions'


def test_queued_cancel_never_invokes_handler(submission):
    from service.任务提交服务 import request_task_cancel
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    request_task_cancel(uid,sid,result['task_id'])
    task=worker.claim_next_task('chat','测试进程-1')
    execution=worker.TaskExecution(task.lease,task.attempt,token=worker.ResearchCancellationToken(task.id,task.session_id))
    handler=AsyncMock()
    asyncio.run(worker.TaskExecutor(None,handlers={'chat':handler}).run_claimed_task(task,execution))
    handler.assert_not_called()
    with factory() as db:
        row=db.get(Task,UUID(task.id));assert row.status=='cancelled'
        event=db.scalar(select(TaskEvent).where(TaskEvent.task_id==row.id));assert event.payload['reason']=='已取消'


@pytest.mark.asyncio
async def test_renewal_independent_of_output_and_db_failure_stops(monkeypatch):
    task,execution=claimed(task_type='chat')
    closed=asyncio.Event()
    async def handler(*args):
        try:await asyncio.Event().wait()
        finally:closed.set()
    monkeypatch.setattr(worker,'CONTROL_SECONDS',.01)
    monkeypatch.setattr(worker,'RENEW_SECONDS',.015)
    renew=Mock(side_effect=[True,False]);monkeypatch.setattr(worker,'renew_task_lease',renew)
    terminal=Mock();release=Mock();monkeypatch.setattr(worker,'finish_task',terminal);monkeypatch.setattr(worker,'release_task_lease',release)
    await asyncio.wait_for(worker.TaskExecutor(None,handlers={'chat':handler}).run_claimed_task(task,execution),1)
    assert closed.is_set() and execution.stop_reason=='lost' and renew.call_count==2
    terminal.assert_not_called();release.assert_not_called()


@pytest.mark.asyncio
async def test_application_executor_start_stop_before_pool_close(monkeypatch):
    import app_main
    from contextlib import asynccontextmanager
    order=[]
    monkeypatch.setattr('core.security.validate_security_configuration',lambda:None)
    monkeypatch.setattr('eval.runtime.langfuse_tracing.get_client',lambda:None)
    monkeypatch.setattr('service.qwen_token_counter.get_qwen_token_counter',lambda:SimpleNamespace(count_text=lambda text:1))
    monkeypatch.setattr('service.session_memory_service.get_session_memory_service',lambda:SimpleNamespace(ping=lambda:True))
    @asynccontextmanager
    async def pool(app):
        order.append('pool-open');app.state.research_checkpointer=object()
        yield
        order.append('pool-close')
    monkeypatch.setattr('service.deep_research_v2.checkpointer.checkpointer_lifespan',pool)
    async def maintenance():order.append('maintenance')
    monkeypatch.setattr('service.scheduler_service.init_scheduler',maintenance)
    monkeypatch.setattr('service.scheduler_service.get_scheduler_service',lambda:SimpleNamespace(stop=lambda:order.append('maintenance-stop')))
    class Executor:
        def __init__(self,pool):pass
        async def start(self):order.append('executor-start')
        async def stop(self):order.append('executor-stop')
    monkeypatch.setattr(worker,'TaskExecutor',Executor)
    async with app_main.lifespan(app_main.app):order.append('serve')
    assert order==['pool-open','maintenance','executor-start','serve','executor-stop','maintenance-stop','pool-close']
    async def fail(self):raise ValueError('启动失败')
    monkeypatch.setattr(Executor,'start',fail)
    with pytest.raises(ValueError,match='启动失败'):
        async with app_main.lifespan(app_main.app):raise AssertionError('不能服务')


def test_lost_trace_is_discarded_and_guard_is_not_an_orm_column(monkeypatch):
    from unittest.mock import MagicMock
    from eval.runtime import tracer
    from core.time_utils import utc_now
    task,execution=claimed(task_type='chat')
    row=SimpleNamespace(id=task.id,session_id=task.session_id,user_id=task.user_id,
        fencing_token=task.lease.fencing_token,status='running')
    db=MagicMock();db.scalar.return_value=utc_now()
    monkeypatch.setattr('core.database.SessionLocal',lambda:db)
    monkeypatch.setattr('service.research_events.lock_task',lambda *a:row)
    record={'_execution':execution,'task_id':UUID(task.id),'agent_name':'chat','model':'fake'}
    tracer._write_one(record)
    assert db.add.call_count==1
    saved=db.add.call_args.args[0];assert not hasattr(saved,'_execution')
    db.reset_mock();row.fencing_token+=1
    tracer._write_one(record)
    assert execution.trace_dropped==1;db.add.assert_not_called();db.commit.assert_not_called()


def test_local_loss_is_latched_even_if_token_unchanged():
    task,execution=claimed()
    execution.stop('lost');execution.stop('cancelled');execution.stop('shutdown')
    assert execution.stop_reason=='lost'
    with pytest.raises(TaskLeaseLost):execution.check(terminal=True,shutdown=True)


def test_failure_event_rollback_preserves_task_status(submission,monkeypatch):
    from sqlalchemy import event
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    task=worker.claim_next_task('chat','测试进程-1')
    def reject(conn,cursor,statement,*args):
        if statement.startswith('INSERT INTO task_events'):raise RuntimeError('终态写入故障')
    engine=factory.kw['bind'];event.listen(engine,'before_cursor_execute',reject)
    try:
        with pytest.raises(RuntimeError):finish_task(task.lease,reason='已取消',error_code='cancelled')
    finally:event.remove(engine,'before_cursor_execute',reject)
    with factory() as db:
        row=db.get(Task,UUID(result['task_id']));assert row.status=='running' and row.next_event_seq==0
        assert db.scalar(select(TaskEvent).where(TaskEvent.task_id==row.id)) is None


def test_all_stale_storage_paths_reject_current_task_token(submission,tmp_path,monkeypatch):
    from service.deep_research_v2.checkpointer import build_pool, LeaseFencedPostgresSaver
    from service.deep_research_v2.budget_ledger import PostgresRuntimeBudget, read_runtime_budget
    from service.agent_history import PostgresAgentHistory, HistoryScope, AgentHistoryError
    from service.deep_research_v2.outline_evidence import save_snapshot
    from service.聊天任务执行 import commit_chat_result
    from service.research_events import ResearchEventRecorder
    from eval.runtime.tracer import _write_one
    from langgraph.checkpoint.base import empty_checkpoint
    from sqlalchemy import func
    from models import ChatMessage, AgentRun, AgentMessage
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'research',{'query':'问题'}))
    first=worker.claim_next_task('research','旧进程-1')
    execution=worker.TaskExecution(first.lease,first.attempt)
    recorder=ResearchEventRecorder(task_id=first.id,session_id=str(sid),user_id=str(uid),lease=first.lease)
    monkeypatch.setenv('RESEARCH_SNAPSHOT_DIR',str(tmp_path/'正式原文'))
    async def check():
        pool=build_pool(factory.kw['bind'].url.set(drivername='postgresql').render_as_string(hide_password=False))
        await pool.open()
        try:
            await pool.wait()
            budget=PostgresRuntimeBudget(pool,first.lease)
            attempt,_=await budget.begin({'_node':'write','node_attempts':{'write':1}},'writing','LeadWriter')
            call=await budget.reserve(attempt,'替身',100)
            assert release_task_lease(first.lease)
            second=worker.claim_next_task('research','新进程-2')
            assert second.lease.fencing_token==first.lease.fencing_token+1
            with bind_execution(execution):
                with pytest.raises(TaskLeaseLost):recorder.record(task_event(recorder.task_id, 1, 'item_started', message='旧执行器'))
                assert not worker.renew_task_lease(first.lease)
                cp=empty_checkpoint();cp['channel_values']={'research':{}};cp['channel_versions']={'research':'1'}
                with pytest.raises(TaskLeaseLost):
                    await LeaseFencedPostgresSaver(pool,lease=first.lease).aput(
                        {'configurable':{'thread_id':first.id,'checkpoint_ns':''}},cp,
                        {'source':'update','step':1,'parents':{}},{'research':'1'})
                with pytest.raises(TaskLeaseLost):await budget.complete(attempt,call,{'total_tokens':1})
                with pytest.raises(TaskLeaseLost):await budget.finish(attempt,1,'completed',1,1)
                history=PostgresAgentHistory(factory)
                scope=HistoryScope(history,first.id,str(sid),str(uid),fencing_token=first.lease.fencing_token)
                with pytest.raises(AgentHistoryError):await history.append(scope,'LeadWriter','output',{},str(uuid4()))
                with pytest.raises(TaskLeaseLost):commit_chat_result(first,execution,recorder,'旧回答','',[])
                with pytest.raises(TaskLeaseLost):save_snapshot({'_task_id':first.id}, {'document_id':'doc_test'})
                _write_one({'_execution':execution,'task_id':UUID(first.id),'agent_name':'旧执行器','model':'替身'})
                assert execution.trace_dropped==1
            assert (await read_runtime_budget(pool,first.id))['charged_tokens']==100
            with factory() as db:
                row=db.get(Task,UUID(first.id));assert row.status=='running' and row.next_event_seq==0
                for model in (TaskEvent,AgentRun,AgentMessage):
                    assert db.scalar(select(func.count()).select_from(model).where(model.task_id==row.id))==0
                assert db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.task_id==row.id,ChatMessage.role=='assistant'))==0
            assert not (tmp_path/'正式原文').exists()
        finally:await pool.close()
    asyncio.run(check())


@pytest.mark.asyncio
async def test_shutdown_slow_cleanup_keeps_shutdown_and_releases(monkeypatch):
    task,execution=claimed(task_type='chat')
    started=asyncio.Event()
    async def handler(*args):
        started.set()
        try:await asyncio.Event().wait()
        finally:await asyncio.sleep(.65)  # 跨过默认 0.5 秒控制轮询。
    executor=worker.TaskExecutor(None,handlers={'chat':handler})
    release=Mock();monkeypatch.setattr(worker,'release_task_lease',release)
    monkeypatch.setattr(worker,'SHUTDOWN_SECONDS',.01)
    run=asyncio.create_task(executor.run_claimed_task(task,execution))
    executor._loops=[run];executor._active[run]=execution
    await started.wait();await executor.stop()
    assert execution.stop_reason=='shutdown'
    release.assert_called_once_with(task.lease)


@pytest.mark.asyncio
async def test_shutdown_total_drain_timeout_does_not_wait_forever(monkeypatch,caplog):
    import logging
    import threading
    from service.任务执行上下文 import database_work
    # PG fixture 的 Alembic fileConfig 会禁用既有 logger；捕获目标 logger 后由 monkeypatch 恢复。
    monkeypatch.setattr(worker.logger, 'disabled', False)
    monkeypatch.setattr(worker.logger, 'level', logging.ERROR)
    monkeypatch.setattr(worker.logger, 'handlers', [caplog.handler])
    monkeypatch.setattr(worker.logger, 'propagate', False)
    task,execution=claimed(task_type='chat')
    gate=threading.Event();started=asyncio.Event()
    async def handler(*args):
        started.set();await database_work(gate.wait,3)
    executor=worker.TaskExecutor(None,handlers={'chat':handler})
    release=Mock();monkeypatch.setattr(worker,'release_task_lease',release)
    monkeypatch.setattr(worker,'SHUTDOWN_SECONDS',.01)
    monkeypatch.setattr(worker,'SHUTDOWN_DRAIN_SECONDS',.03)
    run=asyncio.create_task(executor.run_claimed_task(task,execution))
    executor._loops=[run];executor._active[run]=execution
    await started.wait()
    try:
        await asyncio.wait_for(executor.stop(),.3)
        assert not run.done() and execution.stop_reason=='lost'
        assert '停机回收超时' in caplog.text
        release.assert_not_called()
    finally:
        gate.set();await asyncio.wait_for(run,1)
    release.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_reads_without_row_lock_and_retries_transient_errors(monkeypatch):
    from unittest.mock import MagicMock
    from sqlalchemy.exc import OperationalError
    from service.任务执行上下文 import TaskExecution
    task,_=claimed();execution=TaskExecution(task.lease,task.attempt)
    row=SimpleNamespace(fencing_token=task.lease.fencing_token,status='running',cancel_requested_at=None,
                        session_id=task.session_id,user_id=task.user_id)
    db=MagicMock();db.__enter__.return_value=db
    seen=[]
    def execute(statement):
        seen.append(statement);assert statement._for_update_arg is None
        if len(seen)==1:raise OperationalError('SELECT',{},Exception('连接暂时中断'))
        return SimpleNamespace(one_or_none=lambda:row)
    db.execute.side_effect=execute
    monkeypatch.setattr('core.database.SessionLocal',lambda:db)
    monkeypatch.setattr('core.ownership.require_owned_session',lambda *a:None)
    assert await execution.refresh() is False
    assert execution.stop_reason is None
    assert await execution.refresh() is True
    row.fencing_token+=1
    with pytest.raises(TaskLeaseLost):await execution.refresh()
    assert execution.stop_reason=='lost'


@pytest.mark.asyncio
@pytest.mark.parametrize('recover',[True,False])
async def test_transient_renewal_retries_until_safety_margin(monkeypatch,recover):
    from dataclasses import replace
    from datetime import timedelta
    from core.time_utils import utc_now
    from sqlalchemy.exc import OperationalError
    task,execution=claimed()
    execution.lease=replace(task.lease,lease_until=utc_now()+timedelta(seconds=.15))
    monkeypatch.setattr(worker,'CONTROL_SECONDS',.01)
    monkeypatch.setattr(worker,'RENEW_SECONDS',.02)
    monkeypatch.setattr(worker,'RENEW_SAFETY_SECONDS',.04)
    error=OperationalError('UPDATE',{},Exception('锁超时'))
    calls=[]
    def renew(*a):
        calls.append(1)
        if not recover or len(calls)==1:raise error
        return True
    monkeypatch.setattr(worker,'renew_task_lease',renew)
    work=asyncio.create_task(asyncio.Event().wait())
    monitor=asyncio.create_task(worker.TaskExecutor(None)._watch(execution,work))
    try:
        if recover:
            while len(calls)<2:await asyncio.sleep(.01)
            assert execution.stop_reason is None and not work.done()
            execution.stop('shutdown')
        await asyncio.wait_for(monitor,.5)
        assert len(calls)>=2
        if not recover:assert execution.stop_reason=='lost' and work.cancelled()
    finally:
        work.cancel();monitor.cancel();await asyncio.gather(work,monitor,return_exceptions=True)


@pytest.mark.asyncio
async def test_snapshot_io_does_not_block_stop_lock(monkeypatch):
    import threading
    from unittest.mock import MagicMock
    from service.deep_research_v2 import outline_evidence as archive
    task,execution=claimed()
    gate=threading.Event();entered=threading.Event()
    def save(*args,**kwargs):
        entered.set();gate.wait(3)
    db=MagicMock();db.__enter__.return_value=db
    monkeypatch.setattr('core.database.SessionLocal',lambda:db)
    monkeypatch.setattr('service.research_events.lock_task',lambda *a:object())
    monkeypatch.setattr('service.research_events.validate_task_lease',lambda *a:None)
    monkeypatch.setattr(archive,'_save_snapshot',save)
    with bind_execution(execution):
        saving=asyncio.create_task(asyncio.to_thread(archive.save_snapshot,{'_task_id':task.id},{}))
        assert await asyncio.to_thread(entered.wait,1)
        try:
            await asyncio.wait_for(asyncio.to_thread(execution.stop,'lost'),.25)
            assert execution.stop_reason=='lost'
        finally:gate.set()
        with pytest.raises(TaskLeaseLost):await saving
    db.commit.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,code',[
    ('budget','research_budget_exceeded'),('peer_budget','research_budget_exceeded'),
    ('interrupted','research_interrupted'),('internal','task_execution_failed')])
async def test_internal_cancellation_is_failure_with_stable_code(monkeypatch,kind,code):
    from service.deep_research_v2.stage_runtime import StageBudgetExceeded
    from service.deep_research_v2.service import ResearchStateInterruptedError
    task,execution=claimed()
    async def handler(*args):
        if kind=='budget':raise StageBudgetExceeded('阶段预算超限')
        if kind=='interrupted':raise ResearchStateInterruptedError('仍有待执行节点')
        if kind=='peer_budget':execution.token.cancel(StageBudgetExceeded('并行阶段预算超限'))
        raise worker.ResearchCancelledError('同伴阶段停止')
    finish=Mock();monkeypatch.setattr(worker,'finish_task',finish)
    await worker.TaskExecutor(None,handlers={'research':handler}).run_claimed_task(task,execution)
    finish.assert_called_once()
    assert finish.call_args.kwargs['error_code']==code
    assert not finish.call_args.kwargs.get('cancelled')
    assert execution.stop_reason is None


@pytest.mark.parametrize('user_cancel',[False,True])
def test_finish_uses_database_cancel_flag_not_internal_token(submission,user_cancel):
    from service.任务提交服务 import request_task_cancel
    factory,uid,sid,_=submission
    result=asyncio.run(submit_task(uid,sid,uuid4(),'chat',{'question':'问题'}))
    task=worker.claim_next_task('chat','测试进程-1')
    if user_cancel:request_task_cancel(uid,sid,result['task_id'])
    execution=worker.TaskExecution(task.lease,task.attempt,token=worker.ResearchCancellationToken(task.id,task.session_id))
    execution.token.cancel()
    with bind_execution(execution):
        finish_task(task.lease,reason='阶段预算超限',error_code='research_budget_exceeded')
    with factory() as db:
        row=db.get(Task,UUID(task.id))
        assert row.status==('cancelled' if user_cancel else 'failed')
        assert row.error_code==('cancelled' if user_cancel else 'research_budget_exceeded')
        assert row.error_message==('已取消' if user_cancel else '阶段预算超限')


@pytest.mark.asyncio
async def test_stage_budget_failure_is_preserved_on_shared_token(monkeypatch):
    from service.deep_research_v2 import stage_runtime
    from service.research_control import cancellation_context
    task,execution=claimed()
    agent=SimpleNamespace(name='DeepScout',llm_total_tokens=0,llm_call_count=0)
    execute=stage_runtime.make_execute_stage(task_id=task.id,session_id=task.session_id,agents_of=lambda _:agent)
    async def action(state):
        agent.llm_total_tokens=20
        await asyncio.sleep(1)
        return state
    monkeypatch.setenv('RESEARCH_MAX_LLM_TOKENS','10')
    monkeypatch.setattr(stage_runtime,'POLL_SECONDS',.005)
    with bind_execution(execution),cancellation_context(execution.token):
        with pytest.raises(stage_runtime.StageBudgetExceeded) as raised:
            await execute(action,{},'researching')
    assert execution.token.failure is raised.value
    assert execution.token.is_cancelled() and execution.stop_reason is None


@pytest.mark.asyncio
async def test_refresh_reads_while_another_transaction_holds_task_lock(submission):
    factory,uid,sid,_=submission
    result=await submit_task(uid,sid,uuid4(),'chat',{'question':'问题'})
    task=worker.claim_next_task('chat','测试进程-1')
    execution=worker.TaskExecution(task.lease,task.attempt)
    with factory.begin() as holder:
        holder.execute(select(Task).where(Task.id==UUID(result['task_id'])).with_for_update()).scalar_one()
        assert await asyncio.wait_for(execution.refresh(),1) is True
        assert execution.stop_reason is None
    finish_task(task.lease,reason='测试完成',error_code='test')
