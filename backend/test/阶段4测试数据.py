"""离线图机制测试显式替换存储边界；不作为 PostgreSQL/进程恢复验收证据。"""
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4
from core.time_utils import utc_now
from service.research_events import TaskLease, ResearchEventRecorder
from service.research_control import ResearchCancellationToken
from service.任务执行上下文 import TaskExecution, bind_execution
from service.任务执行器 import ClaimedTask


def claimed(*, task_id=None, session_id=None, user_id=None, task_type='research', attempt=1, payload=None):
    tid, sid, uid, turn = map(str, (task_id or uuid4(), session_id or uuid4(), user_id or uuid4(), uuid4()))
    lease = TaskLease(tid, sid, '测试进程-1', attempt, utc_now(), uid)
    task = ClaimedTask(tid, sid, uid, turn, task_type, payload or (
        {'query': '原始研究问题', 'research_context': {}, 'allowed_domains': []} if task_type == 'research'
        else {'question': '问题', 'history': [], 'search_knowledge': False, 'search_web': False}), attempt, lease)
    execution = TaskExecution(lease, attempt, token=ResearchCancellationToken(tid, sid))
    execution.refresh = AsyncMock()
    return task, execution


@contextmanager
def offline_graph(service, agents):
    from service.deep_research_v2 import service as module
    saver = service.checkpointer
    saver.conn = None
    for agent in agents.values():
        agent.client = SimpleNamespace(close=AsyncMock())
    def recorder(**kwargs):
        kwargs['persist'] = False
        return ResearchEventRecorder(**kwargs)
    with ExitStack() as stack:
        stack.enter_context(patch.object(module, 'for_execution', return_value=saver))
        stack.enter_context(patch.object(module, 'PostgresRuntimeBudget', return_value=None))
        stack.enter_context(patch.object(module, 'PostgresAgentHistory', return_value=None))
        stack.enter_context(patch.object(module, 'StorageCoordinator', return_value=None))
        stack.enter_context(patch.object(module, 'ResearchEventRecorder', side_effect=recorder))
        yield
