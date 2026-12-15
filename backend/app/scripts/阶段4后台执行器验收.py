"""阶段4隔离库验收：服务提交、真实执行器进程、信号恢复与事件容量统计。

必须显式提供已迁移的隔离库 URL；不会建/清空开发库。默认确定性模型替身；
--模型 真实 才使用进程配置的模型。失败也写验收结果.json，不能用离线结果冒充PG验收。
"""
from __future__ import annotations
import argparse
import asyncio
from contextlib import ExitStack
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import UUID, uuid4

BACKEND = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BACKEND/'app'), str(BACKEND)]


def validate_database(url):
    from sqlalchemy.engine import make_url
    parsed = make_url(url)
    if parsed.get_backend_name() != 'postgresql' or not (parsed.database or '').startswith(('阶段4验收_', '阶段2验收_', '阶段3验收_')):
        raise ValueError('验收仅允许阶段4验收_前缀或测试创建的阶段2/3临时库，禁止主库')
    return parsed


def configure_database(url, output):
    parsed = validate_database(url)  # 必须在导入应用、建立连接前拒绝主库。
    for name, value in {'POSTGRES_DB': parsed.database, 'POSTGRES_HOST': parsed.host or 'localhost',
        'POSTGRES_PORT': str(parsed.port or 5432), 'POSTGRES_USER': parsed.username or 'postgres',
        'POSTGRES_PASSWORD': parsed.password or '', 'RESEARCH_CHECKPOINT_DATABASE_URL': url,
        'RESEARCH_SNAPSHOT_DIR': str(output/'研究原文档案'), 'LANGFUSE_ENABLED':'0'}.items():
        os.environ[name] = value


def append(output, filename, row):
    output.mkdir(parents=True, exist_ok=True)
    data=(json.dumps({'time':time.time(),'pid':os.getpid(),**row},ensure_ascii=False,default=str)+'\n').encode()
    fd=os.open(output/filename,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    try:os.write(fd,data)
    finally:os.close(fd)


def records(output,filename):
    path=output/filename
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


async def wait_for(predicate, timeout=120):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        result=predicate()
        if result:return result
        await asyncio.sleep(.1)
    raise TimeoutError('验收条件未在时限内达到')


def model_substitutes(stack, output, barrier=None):
    """只替换外部模型/检索；图、检查点、预算和任务执行器仍用生产实现。"""
    from unittest.mock import patch
    from service.任务执行上下文 import current_execution
    from service.eval.tracer import record_llm_call
    from service.deep_research_v2.budget_ledger import current_runtime_budget
    from service.agent_history import record_agent_message
    from service.deep_research_v2 import service as research
    from service import 聊天任务执行 as chat

    async def request(name):
        execution=current_execution()
        await execution.refresh()
        append(output,'模型请求记录.jsonl',{'kind':'start','task_id':execution.lease.task_id,
            'attempt':execution.attempt,'token':execution.lease.fencing_token,'agent':name,'owner':execution.lease.owner_id})
        if barrier and (barrier=='全部' or name==barrier):
            append(output,'屏障记录.jsonl',{'task_id':execution.lease.task_id,'agent':name,'token':execution.lease.fencing_token})
            while not (output/f'放行-{os.getpid()}').exists():await asyncio.sleep(.05)
        await execution.refresh()
        return execution

    class Client:
        async def close(self):pass

    class Agent:
        def __init__(self,name):
            self.name=name;self.client=Client();self.llm_call_count=0;self.llm_total_tokens=0
        async def process(self,state):
            scope=current_runtime_budget(); call=str(uuid4())
            reserved=await scope[0].reserve(scope[1],'验收替身',10) if scope else None
            await record_agent_message(self.name,'llm_input',{'question':state.get('query')},call)
            execution=await request(self.name)
            if self.name=='LeadWriter':state['final_report']='# 验收报告\n确定性模型完成。'
            if self.name=='CriticMaster':state.update(quality_verdict='pass',quality_score=8,phase='completed')
            self.llm_call_count+=1;self.llm_total_tokens+=10
            if scope:await scope[0].complete(scope[1],reserved,{'total_tokens':10})
            await record_agent_message(self.name,'llm_output',{'content':'完成'},call)
            record_llm_call(self.name,'验收替身',output='完成',usage=SimpleNamespace(prompt_tokens=5,completion_tokens=5,total_tokens=10))
            append(output,'模型请求记录.jsonl',{'kind':'end','task_id':execution.lease.task_id,'token':execution.lease.fencing_token,'agent':self.name})
            return state
    stack.enter_context(patch.object(research,'create_agents',lambda config:{k:Agent(n) for k,n in (
        ('architect','ChiefArchitect'),('scout','DeepScout'),('data_analyst','DataAnalyst'),('writer','LeadWriter'),('critic','CriticMaster'))}))
    async def chunks(*args):
        execution=await request('chat')
        try:
            for text in ('确定性','聊天','回答'):
                execution.check()
                yield {'item_type':'answer','content':text}
                await asyncio.sleep(.02)
            record_llm_call('chat','验收替身',output='确定性聊天回答',usage=SimpleNamespace(prompt_tokens=5,completion_tokens=5,total_tokens=10))
        finally:
            append(output,'模型请求记录.jsonl',{'kind':'closed','task_id':execution.lease.task_id,'token':execution.lease.fencing_token,'agent':'chat'})
    stack.enter_context(patch.object(chat,'get_services',lambda:{'chat_service':SimpleNamespace(generate_chunks=chunks)}))
    stack.enter_context(patch.object(chat,'_documents',lambda *a:[]))


def protected_snapshot(ids, old_token, output):
    from core.database import SessionLocal
    from sqlalchemy import text
    import hashlib
    values={}
    with SessionLocal() as db:
        for table,key in [('task_events','task_id'),('chat_messages','task_id'),('agent_contexts','task_id'),
            ('agent_messages','task_id'),('agent_runs','task_id'),('checkpoints','thread_id'),
            ('checkpoint_blobs','thread_id'),('checkpoint_writes','thread_id')]:
            identifiers=ids if key=='thread_id' else [UUID(i) for i in ids]
            rows=db.execute(text(f'SELECT row_to_json(t) FROM {table} t WHERE {key}=ANY(:ids)'),{'ids':identifiers}).scalars().all()
            values[table]=sorted(json.dumps(r,sort_keys=True,default=str) for r in rows)
        task_rows=db.execute(text("SELECT to_jsonb(t)-'lease_until'-'updated_at' FROM tasks t WHERE id=ANY(:ids)"),{'ids':[UUID(i) for i in ids]}).scalars().all()
        values['任务（排除合法续租时间）']=sorted(json.dumps(r,sort_keys=True,default=str) for r in task_rows)
        attempts=db.execute(text('SELECT row_to_json(a) FROM research_budget_attempts a WHERE task_id=ANY(:ids) AND fencing_token=:token'),
            {'ids':[UUID(i) for i in ids],'token':old_token}).scalars().all()
        values['旧预算尝试']=sorted(json.dumps(r,sort_keys=True,default=str) for r in attempts)
        rows=db.execute(text('SELECT row_to_json(c) FROM research_budget_calls c JOIN research_budget_attempts a USING(attempt_id) '
            'WHERE a.task_id=ANY(:ids) AND a.fencing_token=:token'),{'ids':[UUID(i) for i in ids],'token':old_token}).scalars().all()
        values['旧预算调用']=sorted(json.dumps(r,sort_keys=True,default=str) for r in rows)
    root=output/'研究原文档案'
    values['正式档案']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    return values


async def stale_probes(task, execution, pool, output, *, guard):
    """在被接管的 A 进程内，分别验证本地停止门禁与未停止上下文的数据库令牌门禁。"""
    from service.任务执行上下文 import bind_execution
    from service.research_events import task_event
    from service.research_events import ResearchEventRecorder, renew_task_lease
    from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver
    from service.deep_research_v2.budget_ledger import PostgresRuntimeBudget
    from service.agent_history import PostgresAgentHistory, HistoryScope
    from service.deep_research_v2.outline_evidence import save_snapshot
    from service.聊天任务执行 import commit_chat_result
    from eval.runtime.tracer import _write_one
    from langgraph.checkpoint.base import empty_checkpoint
    recorder=ResearchEventRecorder(task_id=task.id,session_id=task.session_id,user_id=task.user_id,lease=task.lease)
    saver=LeaseFencedPostgresSaver(pool,lease=task.lease)
    cp=empty_checkpoint();cp['channel_values']={'research':{}};cp['channel_versions']={'research':'1'}
    async def checkpoint():
        return await saver.aput({'configurable':{'thread_id':task.id,'checkpoint_ns':''}},cp,{'source':'update','step':999,'parents':{}},{'research':'1'})
    history=PostgresAgentHistory()
    scope=HistoryScope(history,task.id,task.session_id,task.user_id,fencing_token=task.lease.fencing_token)
    async def history_write():return await history.append(scope,'LeadWriter','llm_output',{'content':'旧执行器'},str(uuid4()))
    async def budget():return await PostgresRuntimeBudget(pool,task.lease).complete('旧尝试','旧请求',{'total_tokens':1})
    checks={
        '事件':lambda:recorder.record(task_event(recorder.task_id, 1, 'item_started', message='旧执行器')),
        '检查点':checkpoint,
        '回答':lambda:commit_chat_result(task,execution,recorder,'旧执行器','',[]),
        '续租':lambda:renew_task_lease(task.lease),
        '预算':budget,
        '历史':history_write,
        '追踪':lambda:_write_one({'_execution':execution,'task_id':UUID(task.id),'agent_name':'旧执行器','model':'替身'}),
        '档案':lambda:save_snapshot({'_task_id':task.id,'_user_id':task.user_id,'session_id':task.session_id},
            {'document_id':'doc_old','body_quality':{}}),
    }
    import inspect
    with bind_execution(execution):
        for name,action in checks.items():
            assert guard != '数据库令牌' or execution.stop_reason is None
            dropped=execution.trace_dropped
            try:
                result=action()
                if inspect.isawaitable(result):result=await result
                rejected=(result is False or (name=='追踪' and execution.trace_dropped>dropped))
            except BaseException as exc:
                from service.research_events import TaskLeaseLost
                from service.agent_history import AgentHistoryError
                rejected=isinstance(exc,(TaskLeaseLost,AgentHistoryError))
                error=type(exc).__name__
            else:error=None
            append(output,'旧令牌拒写记录.jsonl',{'task_id':task.id,'guard':guard,'local_stop':execution.stop_reason,'path':name,'rejected':rejected,'error':error})
            assert rejected, f'旧执行器仍可写入{name}'


async def child(args, output):
    from service.deep_research_v2.checkpointer import checkpointer_lifespan
    from service.任务执行器 import TaskExecutor
    from service.eval.tracer import shutdown_tracer
    from sqlalchemy import event
    from sqlalchemy.engine import Engine
    @event.listens_for(Engine,'before_cursor_execute')
    def before_sql(conn,cursor,statement,parameters,context,many):
        if statement.lstrip().upper().startswith('INSERT INTO TASK_EVENTS'):
            context.stage4_started=time.monotonic()
    @event.listens_for(Engine,'after_cursor_execute')
    def after_sql(conn,cursor,statement,parameters,context,many):
        if hasattr(context,'stage4_started'):
            append(output,'事件写入延迟.jsonl',{'seconds':time.monotonic()-context.stage4_started})
    app=SimpleNamespace(state=SimpleNamespace())
    stop=asyncio.Event();loop=asyncio.get_running_loop()
    for sig in (signal.SIGTERM,signal.SIGINT):loop.add_signal_handler(sig,stop.set)
    class ClaimLog(logging.Handler):
        def emit(self,record):
            if record.msg.startswith('领取 task='):
                tid,owner,token,attempt,kind=record.args
                append(output,'领取记录.jsonl',dict(task_id=tid,owner=owner,token=token,attempt=attempt,task_type=kind))
    logging.getLogger('service.任务执行器').addHandler(ClaimLog())
    with ExitStack() as stack:
        if args.模型=='替身':model_substitutes(stack,output,args.阻塞阶段)
        async with checkpointer_lifespan(app):
            executor=TaskExecutor(app.state.research_checkpointer)
            if args.中断点 in {'待合并结果','终态未交付'}:
                from unittest.mock import patch
                from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver
                original_put=LeaseFencedPostgresSaver.aput
                blocked=False
                async def put(saver,config,checkpoint,metadata,new_versions):
                    nonlocal blocked
                    channels=checkpoint.get('channel_values',{})
                    pending=args.中断点=='待合并结果' and 'branch:to:write' in channels
                    terminal=args.中断点=='终态未交付' and (channels.get('research') or {}).get('status')=='completed'
                    async def barrier():
                        append(output,'屏障记录.jsonl',{'task_id':saver.lease.task_id,'agent':args.中断点,'token':saver.lease.fencing_token})
                        while not (output/f'放行-{os.getpid()}').exists():await asyncio.sleep(.05)
                    if pending and not blocked:
                        blocked=True
                        await barrier()
                    result=await original_put(saver,config,checkpoint,metadata,new_versions)
                    if terminal and not blocked:
                        blocked=True
                        await barrier()
                    return result
                stack.enter_context(patch.object(LeaseFencedPostgresSaver,'aput',put))
            if args.中断点=='首检查点前':
                run_without_checkpoint=executor.run_claimed_task
                async def before_checkpoint(task,execution):
                    append(output,'屏障记录.jsonl',{'task_id':task.id,'agent':'首检查点前','token':task.lease.fencing_token})
                    while not (output/f'放行-{os.getpid()}').exists():await asyncio.sleep(.05)
                    await run_without_checkpoint(task,execution)
                executor.run_claimed_task=before_checkpoint
            if args.旧令牌探针:
                run=executor.run_claimed_task
                async def with_probe(task,execution):
                    await run(task,execution)
                    if execution.stop_reason=='lost':
                        await stale_probes(task,execution,app.state.research_checkpointer_pool,output,guard='本地停止')
                        from service.任务执行上下文 import TaskExecution
                        fresh = TaskExecution(task.lease, task.attempt)
                        await stale_probes(task,fresh,app.state.research_checkpointer_pool,output,guard='数据库令牌')
                executor.run_claimed_task=with_probe
            await executor.start()
            try:await stop.wait()
            finally:await executor.stop()
    shutdown_tracer()


def spawn(args, output, *, barrier=None, probe=False, interrupt_at=None):
    # URL通过环境传给子进程，不进入进程参数或日志。
    env=os.environ.copy();env['STAGE4_DATABASE_URL']=args.数据库
    cmd=[sys.executable,str(Path(__file__).resolve()),'执行器子进程','--输出',str(output),'--模型',args.模型]
    if barrier:cmd+=['--阻塞阶段',barrier]
    if probe:cmd+=['--旧令牌探针']
    if interrupt_at:cmd+=['--中断点',interrupt_at]
    log=(output/'进程日志.txt').open('a')
    try:return subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    finally:log.close()


def snapshot_tasks(ids):
    from core.database import SessionLocal
    from models import Task
    from sqlalchemy import select
    with SessionLocal() as db:
        return {str(t.id):{'status':t.status,'token':t.fencing_token,'attempt':t.attempt,
            'interrupted_count':t.interrupted_count,'owner':t.owner_id,'next_event_seq':t.next_event_seq,'lease_until':str(t.lease_until)}
            for t in db.scalars(select(Task).where(Task.id.in_([UUID(t) for t in ids])))}


def summary(output, ids):
    from core.database import SessionLocal
    from sqlalchemy import text
    with SessionLocal() as db:
        rows=db.execute(text('SELECT task_id,seq,event_type,attempt,payload FROM task_events WHERE task_id=ANY(:ids) ORDER BY task_id,seq'),
                        {'ids':[UUID(i) for i in ids]}).mappings().all()
        stats=db.execute(text("SELECT task_id,attempt,event_type,count(*) AS rows,"
            "sum(octet_length(convert_to(payload::text,'UTF8'))) AS utf8_bytes,"
            "sum(pg_column_size(payload)) AS column_bytes FROM task_events WHERE task_id=ANY(:ids) "
            "GROUP BY task_id,attempt,event_type"),{'ids':[UUID(i) for i in ids]}).mappings().all()
        sizes=db.execute(text("SELECT pg_table_size('task_events') AS table_bytes,pg_indexes_size('task_events') AS index_bytes")).mappings().one()
    (output/'事件账本.json').write_text(json.dumps([dict(r) for r in rows],ensure_ascii=False,default=str,indent=2))
    (output/'事件容量统计.json').write_text(json.dumps({'分组':[dict(r) for r in stats],'全隔离库事件表':dict(sizes),
        '粒度':'聊天逐片；研究节点/章节内部事件，未模拟研究模型delta','事件INSERT耗时秒':[r['seconds'] for r in records(output,'事件写入延迟.jsonl')],
        '延迟口径':'仅SQLAlchemy事件INSERT语句，不包含COMMIT；检查点驱动写入不在本计时内'},ensure_ascii=False,default=str,indent=2))
    return snapshot_tasks(ids)


def assert_delivery(ids):
    from core.database import SessionLocal
    from sqlalchemy import select
    from models import Task, TaskEvent, ChatMessage
    with SessionLocal() as db:
        for ident in ids:
            task=db.get(Task,UUID(ident))
            messages=db.scalars(select(ChatMessage).where(ChatMessage.task_id==task.id,ChatMessage.role=='assistant')).all()
            events=db.scalars(select(TaskEvent).where(TaskEvent.task_id==task.id).order_by(TaskEvent.seq)).all()
            assert len(messages)==1 and messages[0].content.strip(), '未保存唯一完整回答'
            assert [e.seq for e in events]==list(range(1,task.next_event_seq+1)), '事件序号不连续'
            completed=[e for e in events if e.event_type=='task_completed']
            assert len(completed)==1 and completed[0].attempt==task.attempt, '完成事件重复或attempt不符'
            assert task.lease_until is None and task.owner_id is None, '终态没有清租约'


async def submit_examples(args, output, kinds):
    from core.database import SessionLocal
    from models import User, ChatSession
    from service.任务提交服务 import submit_task
    from service.conversation_service import ConversationService
    from unittest.mock import patch
    uid,sid=uuid4(),uuid4()
    with SessionLocal.begin() as db:
        db.add(User(id=uid,username=str(uid),email=f'{uid}@example.invalid',hashed_password='isolated-test'))
        db.flush();db.add(ChatSession(id=sid,user_id=uid))
    with ExitStack() as stack:
        if args.模型=='替身':
            conversation=ConversationService.__new__(ConversationService)
            conversation.get_prompt_history=lambda *a,**k:[]
            stack.enter_context(patch('service.任务提交服务.get_conversation_service',lambda:conversation))
            stack.enter_context(patch('service.research_context_service.get_research_context_service',
                lambda:SimpleNamespace(build=lambda **k:{'original_query':k['current_query'],'resolved_query':k['current_query'],'conversation_context':[]})))
        results=[]
        for kind in kinds:
            payload={'query':args.问题} if kind=='research' else {'question':args.问题,'search_knowledge':False,'search_web':False}
            results.append(await submit_task(str(uid),str(sid),str(uuid4()),kind,payload))
    metadata={'user_id':str(uid),'session_id':str(sid),'tasks':results}
    (output/'提交结果.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    return metadata


async def scenario(args, output):
    children=[]; started=time.monotonic(); details={}
    try:
        if args.场景=='提交':
            metadata=await submit_examples(args,output,['chat','research'])
            details['提交']=metadata
            if args.仅提交:return details
            children.append(spawn(args,output))
        elif args.场景=='并发':
            kinds=['research']*args.研究数+['chat']*args.聊天数
            metadata=await submit_examples(args,output,kinds)
            for _ in range(args.进程数):children.append(spawn(args,output,barrier='全部'))
            expected=min(args.研究数,2*args.进程数)+min(args.聊天数,5*args.进程数)
            await wait_for(lambda:len(records(output,'屏障记录.jsonl'))>=expected,args.超时)
            ids=[r['task_id'] for r in metadata['tasks']]
            before=snapshot_tasks(ids);details['阻塞时任务']=before
            assert sum(r['status']=='running' for r in before.values())==expected
            for child_process in children:(output/f'放行-{child_process.pid}').touch()
        elif args.场景=='取消验收':
            metadata=await submit_examples(args,output,[args.任务类型])
            executor=spawn(args,output,barrier='全部');children.append(executor)
            await wait_for(lambda:records(output,'屏障记录.jsonl'),args.超时)
            ids=[r['task_id'] for r in metadata['tasks']]
            starts=[r for r in records(output,'模型请求记录.jsonl') if r['kind']=='start']
            env=os.environ.copy();env['STAGE4_DATABASE_URL']=args.数据库
            with (output/'进程日志.txt').open('a') as log:
                canceller=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'取消',
                    '--输出',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT)
            children.append(canceller)
            await wait_for(lambda:canceller.poll() is not None,args.超时)
            assert canceller.returncode==0
            await wait_for(lambda:all(v['status']=='cancelled' for v in snapshot_tasks(ids).values()),args.超时)
            # 放行后仍不得重启模型；等控制轮询和请求回收完成，再检查记录。
            (output/f'放行-{executor.pid}').touch()
            await asyncio.sleep(1.2)
            assert [r for r in records(output,'模型请求记录.jsonl') if r['kind']=='start']==starts
            from core.database import SessionLocal
            from models import TaskEvent, ChatMessage
            from sqlalchemy import select, func
            with SessionLocal() as db:
                events=db.scalars(select(TaskEvent).where(TaskEvent.task_id==UUID(ids[0]),TaskEvent.event_type=='task_failed')).all()
                assert len(events)==1 and events[0].payload['reason']=='已取消'
                assert events[0].payload['error_code']=='cancelled'
                assert db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.task_id==UUID(ids[0]),ChatMessage.role=='assistant'))==0
            details['任务']=summary(output,ids)
            details['取消前模型请求数']=len(starts)
            details['取消后模型请求数']=len([r for r in records(output,'模型请求记录.jsonl') if r['kind']=='start'])
            return details
        elif args.场景 in {'崩溃恢复','暂停接管'}:
            metadata=await submit_examples(args,output,[args.任务类型])
            barrier=('DeepScout' if args.任务类型=='research' else 'chat') if args.中断点=='节点已完成' else None
            first=spawn(args,output,barrier=barrier,probe=args.场景=='暂停接管',interrupt_at=args.中断点);children.append(first)
            await wait_for(lambda:records(output,'屏障记录.jsonl'),args.超时)
            ids=[r['task_id'] for r in metadata['tasks']]
            details['中断前']=snapshot_tasks(ids)
            os.kill(first.pid,signal.SIGKILL if args.场景=='崩溃恢复' else signal.SIGSTOP)
            if args.场景=='崩溃恢复':await asyncio.to_thread(first.wait)
            second=spawn(args,output,barrier=('LeadWriter' if args.任务类型=='research' else 'chat') if args.场景=='暂停接管' else None);children.append(second)
            await wait_for(lambda:all(v['token']>=2 for v in snapshot_tasks(ids).values()),args.超时)
            if args.场景=='暂停接管':
                await wait_for(lambda:any(r['pid']==second.pid for r in records(output,'屏障记录.jsonl')),args.超时)
                before=summary(output,ids);details['接管后']=before
                protected=protected_snapshot(ids,1,output)
                (output/f'放行-{first.pid}').touch();os.kill(first.pid,signal.SIGCONT)
                await wait_for(lambda:len(records(output,'旧令牌拒写记录.jsonl'))>=16,args.超时)
                probes=records(output,'旧令牌拒写记录.jsonl')
                assert len(probes)==16 and all(r['rejected'] for r in probes)
                database_probes=[r for r in probes if r['guard']=='数据库令牌']
                assert len(database_probes)==8 and all(r['local_stop'] is None for r in database_probes)
                after=snapshot_tasks(ids)
                assert all(after[t]['next_event_seq']==before[t]['next_event_seq'] for t in ids)
                assert protected_snapshot(ids,1,output)==protected,'旧执行器改变了任务所属存储'
                details['旧执行器拒写']=probes
                (output/f'放行-{second.pid}').touch()
        else:raise ValueError('未知场景')
        ids=[r['task_id'] for r in metadata['tasks']]
        await wait_for(lambda:all(v['status'] in {'completed','failed','cancelled'} for v in snapshot_tasks(ids).values()),args.超时)
        details['任务']=summary(output,ids)
        assert all(v['status']=='completed' for v in details['任务'].values()),'任务没有全部完成'
        assert_delivery(ids)
        claims=records(output,'领取记录.jsonl')
        expected_attempt=2 if args.场景 in {'崩溃恢复','暂停接管'} else 1
        for tid in ids:
            own=[c for c in claims if c['task_id']==tid]
            assert len(own)==expected_attempt and [c['attempt'] for c in own]==list(range(1,expected_attempt+1))
        if args.场景 in {'崩溃恢复','暂停接管'} and args.任务类型=='research':
            requests=[r for r in records(output,'模型请求记录.jsonl') if r['kind']=='start' and r['agent']=='ChiefArchitect']
            if args.模型=='替身':assert len(requests)==1,'已提交Architect被重跑'
            if args.模型=='替身' and args.中断点=='待合并结果':
                assert len([r for r in records(output,'模型请求记录.jsonl') if r['kind']=='start' and r['agent']=='DataAnalyst'])==1
            if args.模型=='替身' and args.中断点=='终态未交付':
                assert not [r for r in records(output,'模型请求记录.jsonl') if r.get('attempt')==2 and r['kind']=='start']
        details['耗时秒']=time.monotonic()-started
        return details
    finally:
        for process in children:
            if process.poll() is None:
                os.kill(process.pid,signal.SIGCONT)
                process.terminate()
        for process in children:
            if process.poll() is None:
                try:await asyncio.wait_for(asyncio.to_thread(process.wait),20)
                except asyncio.TimeoutError:
                    process.kill();await asyncio.to_thread(process.wait)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('场景',choices=['提交','执行器子进程','并发','崩溃恢复','暂停接管','汇总','取消','取消验收'])
    p.add_argument('--数据库',default=os.getenv('STAGE4_DATABASE_URL',''))
    p.add_argument('--输出',type=Path,default=Path(os.environ['STAGE4_ACCEPTANCE_OUTPUT_DIR']) if os.getenv('STAGE4_ACCEPTANCE_OUTPUT_DIR') else BACKEND/'eval/data'/('数据库重建阶段4验收-'+datetime.now().strftime('%Y%m%d-%H%M%S')))
    p.add_argument('--模型',choices=['替身','真实'],default='替身')
    p.add_argument('--中断点',choices=['节点已完成','首检查点前','待合并结果','终态未交付'],default='节点已完成')
    p.add_argument('--旧令牌探针',action='store_true')
    p.add_argument('--阻塞阶段');p.add_argument('--仅提交',action='store_true')
    p.add_argument('--问题',default='用中文概述公开研究的结论与局限')
    p.add_argument('--任务类型',choices=['chat','research'],default='research')
    p.add_argument('--进程数',type=int,default=2);p.add_argument('--研究数',type=int,default=2);p.add_argument('--聊天数',type=int,default=3)
    p.add_argument('--超时',type=float,default=240);p.add_argument('--任务ID')
    return p


def main():
    args=parser().parse_args();output=args.输出.resolve()
    validate_database(args.数据库)
    output.mkdir(parents=True,exist_ok=True);configure_database(args.数据库,output)
    from dotenv import load_dotenv
    load_dotenv(BACKEND/'.env', override=False)
    logging.basicConfig(level=logging.INFO)
    if args.场景=='执行器子进程':return asyncio.run(child(args,output))
    result={'日期':datetime.now().isoformat(),'场景':args.场景,'模型':args.模型,'状态':'failed'}
    try:
        if args.场景 in {'汇总','取消'}:
            metadata=json.loads((output/'提交结果.json').read_text())
            if args.场景=='取消':
                from service.任务提交服务 import request_task_cancel
                result['取消']=request_task_cancel(metadata['user_id'],metadata['session_id'],args.任务ID or metadata['tasks'][0]['task_id'])
            result['详情']=summary(output,[t['task_id'] for t in metadata['tasks']])
        else:result['详情']=asyncio.run(scenario(args,output))
        result['状态']='passed'
    except BaseException as exc:
        result['错误类型']=type(exc).__name__;result['错误']=str(exc)
        raise
    finally:
        (output/'验收结果.json').write_text(json.dumps(result,ensure_ascii=False,default=str,indent=2))


if __name__=='__main__':main()
