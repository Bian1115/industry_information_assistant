"""研究读取先校验归属，后读取检查点；HTTP 入口已删除。"""
import asyncio
from unittest.mock import AsyncMock
import pytest
from service import 任务提交服务 as service


def test_authorization_precedes_checkpoint(monkeypatch):
    def denied(*args): raise PermissionError('不属于用户')
    monkeypatch.setattr(service, 'read_task', denied)
    read = AsyncMock()
    monkeypatch.setattr('service.deep_research_v2.service.DeepResearchV2Service.read_state', read)
    with pytest.raises(PermissionError): asyncio.run(service.read_state('u','s','t',object()))
    read.assert_not_called()


def test_authoritative_status_preserves_saved_research(monkeypatch):
    monkeypatch.setattr(service, 'read_task', lambda *args: {'status':'failed','error_message':'已记录错误','task_type':'research','graph_version':None,'lease_until':None,'delivered_event_id':None})
    monkeypatch.setattr('service.deep_research_v2.service.DeepResearchV2Service.read_state', AsyncMock(return_value={
        'exists':True, 'research':{'final_report':'已保存报告','raw_sources':[{'content':'来源正文'}]}}))
    result = asyncio.run(service.read_state('u','s','t',object()))
    assert result['task_status'] == 'failed' and result['error'] == '已记录错误'
    assert result['draft']['raw_sources'][0]['content'] == '来源正文'
