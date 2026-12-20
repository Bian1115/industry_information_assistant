"""研究终态补交只调用交付事务，不再执行图。"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from service.deep_research_v2 import service as module
from service.deep_research_v2.delivery import ResearchDeliveryError
from service.deep_research_v2.state import GRAPH_VERSION
from service.任务执行上下文 import bind_execution
from 阶段4测试数据 import claimed, offline_graph


@pytest.mark.asyncio
@pytest.mark.parametrize('fail', [False, True])
async def test_terminal_delivery_without_agent_calls(monkeypatch, fail):
    service=module.DeepResearchV2Service(InMemorySaver())
    task, execution=claimed()
    state=SimpleNamespace(values={'research':{'status':'completed','final_report':'已有报告','graph_version':GRAPH_VERSION}},
        next=(),tasks=(),config={'configurable':{'checkpoint_id':'终态'}})
    graph=SimpleNamespace(aget_state=AsyncMock(return_value=state),astream=Mock(side_effect=AssertionError('不能重跑')))
    monkeypatch.setattr(module,'build_graph',lambda *a,**k:graph)
    monkeypatch.setattr(module,'create_agents',lambda *a:{})
    commit=Mock(side_effect=ResearchDeliveryError('注入失败')) if fail else Mock(return_value='完成事件')
    monkeypatch.setattr(module,'make_commit_result',lambda **k:commit)
    with offline_graph(service,{}),bind_execution(execution):
        if fail:
            with pytest.raises(ResearchDeliveryError):
                [e async for e in service.execute_leased(task,execution)]
        else:
            events = [e async for e in service.execute_leased(task, execution)]
            assert events[0].item_type == 'task' and events[0].payload['resumed']
            assert events[1:] == ['完成事件']
    commit.assert_called_once_with(state); graph.astream.assert_not_called()
