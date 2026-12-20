"""阶段5进程验收入口；先保护隔离库，再导入应用。仅由测试程序调用。"""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import UUID

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / 'app'), str(BACKEND / 'test')]


def configure():
    from sqlalchemy.engine import make_url
    from conftest import validate_test_database
    raw = os.environ['STAGE5_DATABASE_URL']
    url = make_url(raw)
    # 管理库和开发库都不是此进程入口的目标，只允许本用例随机迁移库。
    if os.getenv('STAGE3_POSTGRES') != '1' or not (url.database or '').startswith('阶段2验收_'):
        raise RuntimeError('阶段5进程只允许随机隔离验收库，禁止主库')
    validate_test_database(raw)
    for key, value in [('HOST', url.host), ('PORT', url.port or 5432), ('USER', url.username),
                       ('PASSWORD', url.password or ''), ('DB', url.database)]:
        os.environ['POSTGRES_' + key] = str(value)
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import core.database as database
    from service import session_retention_service as retention
    engine = create_engine(url)
    factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    database.SessionLocal = retention.SessionLocal = factory
    return retention, factory, engine


def wait_file(path, timeout=15):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline: raise TimeoutError('等待进程同步点超时：' + path.name)
        time.sleep(.02)


def probe(output, delta, kind='目录'):
    # 文件锁仅保护计数器，不包围清单处理，不能替代被测 PG 清单行锁。
    with (output / '探针锁').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = output / '并发探针.json'
        data = json.loads(path.read_text()) if path.exists() else {'当前':0, '峰值':0, '目录次数':0, 'Redis次数':0}
        data['当前'] += delta
        data['峰值'] = max(data['峰值'], data['当前'])
        if delta > 0: data[kind + '次数'] += 1
        path.write_text(json.dumps(data, ensure_ascii=False))


def worker(args):
    retention, factory, engine = configure()
    from 阶段5测试数据 import timeline, write_json
    output = args.output
    def stop(point):
        if args.point == point:
            timeline(output, '到达强杀点', 位置=point)
            (output / '强杀点已到达').write_text(point)
            os.kill(os.getpid(), signal.SIGSTOP)
    from service import research_snapshot_retention as snapshots
    from service import session_memory_service as memories
    original_directory = snapshots.remove_session_snapshots
    def remove(uid, sid):
        probe(output, 1)
        try:
            (output / '目录已进入').touch()
            if args.point == '并发持锁': wait_file(output / '允许目录退出')
            original_directory(uid, sid)
            stop('删目录后')
        finally: probe(output, -1)
    snapshots.remove_session_snapshots = remove
    def redis_delete(*, user_id, session_id):
        probe(output, 1, 'Redis')
        try:
            # 跨进程替身只操作本用例文件，绝不连接日常Redis。
            key = memories.RedisSessionMemoryService._key(None, user_id, session_id)
            with (output / 'Redis替身锁').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                path = output / 'Redis替身键.json'
                keys = json.loads(path.read_text())
                keys = [item for item in keys if item != key]
                path.write_text(json.dumps(keys, ensure_ascii=False))
            time.sleep(.05)
        finally: probe(output, -1, 'Redis')
    memories.get_session_memory_service = lambda: SimpleNamespace(invalidate=redis_delete)
    checkpoint = retention._delete_task_checkpoints
    def sql(db, ids):
        checkpoint(db, ids); stop('检查点SQL后')
    retention._delete_task_checkpoints = sql
    own = retention._try_own_purge
    def after_a(*a):
        stop('A提交后'); return own(*a)
    retention._try_own_purge = after_a
    try:
        if args.role == '旧执行者':
            from service import 任务执行器 as executor
            from service.任务执行上下文 import TaskExecution, bind_execution
            from service.deep_research_v2.checkpointer import build_pool
            from service.deep_research_v2.budget_ledger import PostgresRuntimeBudget
            from service.agent_history import PostgresAgentHistory, HistoryScope
            from eval.runtime import tracer
            from 阶段5测试数据 import probe_deleted_writes
            task = executor.claim_next_task('research', '阶段5旧执行进程')
            assert task and task.session_id == args.sid
            execution = TaskExecution(task.lease, task.attempt)
            case = SimpleNamespace(url=os.environ['STAGE5_DATABASE_URL'], factory=factory, output=output)
            async def exercise():
                pool = build_pool(case.url); await pool.open()
                try:
                    await pool.wait()
                    with bind_execution(execution):
                        budget = PostgresRuntimeBudget(pool, task.lease)
                        attempt, _ = await budget.begin({'_node':'write'}, 'writing', 'LeadWriter')
                        call = await budget.reserve(attempt, '受控模型', 10)
                        history = PostgresAgentHistory(factory)
                        scope = HistoryScope(history, task.id, task.session_id, task.user_id,
                                             fencing_token=task.lease.fencing_token)
                        await history.append(scope, 'LeadWriter', 'output', {'旧消息':'正文'}, str(__import__('uuid').uuid4()))
                    # 不启动追踪消费者，确实把删除前记录放入队列，恢复后消费同一记录。
                    assert tracer.TRACE_ENABLED and tracer._worker is None
                    tracer._queue.put({'_execution':execution, 'task_id':UUID(task.id), 'agent_name':'旧执行者', 'model':'替身'})
                    timeline(output, '旧执行者已排队追踪并暂停', 任务=task.id)
                    (output / '旧执行者已暂停').touch()
                    os.kill(os.getpid(), signal.SIGSTOP)
                    assert execution.stop_reason is None
                    refused = await probe_deleted_writes(case, task, execution, attempt_id=attempt, call_id=call,
                                                         trace_record=tracer._queue.get_nowait())
                    tracer._queue.task_done()
                    assert len(refused) == 16
                    await execution.refresh()  # 预期 TaskLeaseLost，单独记录控制停止。
                finally: await pool.close()
            from service.research_events import TaskLeaseLost
            try: asyncio.run(exercise())
            except TaskLeaseLost:
                assert execution.stop_reason == 'lost'
                timeline(output, '旧执行者控制检查停止')
            else: raise AssertionError('删除后控制检查必须失权')
            result = {'旧执行者':'已拒写并停止'}
        elif args.role == '删除':
            from dataclasses import asdict
            result = asdict(retention.delete_session_with_purge(args.sid, args.uid))
        else:
            value = retention._process_one_purge(session_id=UUID(args.sid))
            result = list(map(str, value)) if value else None
        write_json(output / (args.name + '结果.json'), result)
    finally: engine.dispose()


def coordinator(args):
    retention, factory, engine = configure()
    from 阶段5测试数据 import snapshot, write_json, timeline
    output = args.output
    processes = []
    def start(role, name, point=''):
        process = subprocess.Popen([sys.executable, __file__, role, '--sid', args.sid, '--uid', args.uid,
            '--output', str(output), '--name', name, '--point', point])
        processes.append(process)
        return process
    def finish(process):
        assert process.wait(timeout=30) == 0, '子进程验收失败'
    try:
        if args.point == '并发':
            first = start('消费', '清理者一', '并发持锁')
            wait_file(output / '目录已进入')
            second = start('消费', '清理者二')
            finish(second)
            assert json.loads((output / '清理者二结果.json').read_text()) is None
            (output / '允许目录退出').touch(); finish(first)
            data = json.loads((output / '并发探针.json').read_text())
            assert data == {'当前':0, '峰值':1, '目录次数':1, 'Redis次数':1}
        elif args.point == '旧执行者':
            first = start('旧执行者', '旧执行者')
            wait_file(output / '旧执行者已暂停')
            # 确认进程实际进入停止状态，而不只看它先写出的文件。
            os.waitpid(first.pid, os.WUNTRACED)
            write_json(output / '清理前快照.json', snapshot(factory))
            delete_worker = start('删除', '删除者'); finish(delete_worker)
            timeline(output, '删除进程已提交并补清')
            before = snapshot(factory)
            write_json(output / '删除后恢复前快照.json', before)
            os.kill(first.pid, signal.SIGCONT); finish(first)
            after = snapshot(factory)
            assert before == after, '恢复的旧进程产生了持久化数据'
        else:
            first = start('删除', '被强杀者', args.point)
            wait_file(output / '强杀点已到达')
            os.waitpid(first.pid, os.WUNTRACED)
            os.kill(first.pid, signal.SIGKILL); first.wait(timeout=5)
            timeline(output, '已强杀清理进程', 位置=args.point)
            before = snapshot(factory)
            write_json(output / '崩溃后快照.json', before)
            purge = before['清单'][0]
            assert purge['status'] == 'pending' and purge['attempts'] == 0
            recovery = start('消费', '恢复者'); finish(recovery)
        after = snapshot(factory)
        assert after['清单'][0]['status'] == 'done' and after['清单'][0]['attempts'] == 1
        for name in ('tasks','chat_sessions','chat_messages','task_events','research_budgets','research_budget_attempts',
                     'research_budget_calls','agent_contexts','agent_messages','agent_runs','checkpoints','checkpoint_blobs','checkpoint_writes'):
            assert after['各表行数'][name] == 0, name
        assert not after['档案文件']
        assert json.loads((output / 'Redis替身键.json').read_text()) == []
        write_json(output / '进程验收结果.json', {'状态':'passed', '场景':args.point, '清理后':after})
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        engine.dispose()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['编排','删除','消费','旧执行者'])
    parser.add_argument('--sid', required=True); parser.add_argument('--uid', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', default='工作器'); parser.add_argument('--point', default='')
    args = parser.parse_args()
    if args.role == '编排': coordinator(args)
    else: worker(args)
