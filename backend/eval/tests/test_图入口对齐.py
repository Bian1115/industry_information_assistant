"""真实图经 execute_leased 执行；模型与数据库边界使用明确替身。"""
import pytest
from unittest.mock import AsyncMock
from langgraph.checkpoint.memory import InMemorySaver
from service.deep_research_v2 import service as module
from service.deep_research_v2.delivery import build_complete_event, checkpoint_id_of
from service.任务执行上下文 import bind_execution
from 阶段4测试数据 import claimed, offline_graph
from eval.tests.test_单主链路图 import make_agents, FakeAgent, writes_report


@pytest.mark.asyncio
async def test_graph_failure_propagates_and_resume_does_not_replan(monkeypatch):
    calls={'n':0}
    def write(state):
        calls['n']+=1
        if calls['n']==1: raise RuntimeError('注入写作失败')
        writes_report(state)
    agents=make_agents(writer=FakeAgent('LeadWriter',write))
    service=module.DeepResearchV2Service(InMemorySaver())
    task, execution=claimed()
    monkeypatch.setattr(module,'create_agents',lambda *a:agents)
    def factory(**kw):
        return lambda state: kw['recorder'].record(build_complete_event(state.values['research'],
            task_id=task.id, checkpoint_id=checkpoint_id_of(state), attempt=task.attempt))
    monkeypatch.setattr(module,'make_commit_result',factory)
    with offline_graph(service,agents),bind_execution(execution):
        with pytest.raises(RuntimeError,match='注入写作失败'):
            [e async for e in service.execute_leased(task,execution)]
        events=[e async for e in service.execute_leased(task,execution)]
    assert events[0].event_type == 'item_started' and events[0].item_type == 'task' and events[0].payload['resumed'] and events[-1].event_type=='task_completed'
    assert len(agents['architect'].calls)==1 and calls['n']==2
