"""执行器自动恢复判定；完整 pending result 图测试见 test_待合并节点结果恢复。"""
from types import SimpleNamespace
from service.deep_research_v2.service import _snapshot_resume_state


def test_saved_result_without_next_is_resumable():
    state=SimpleNamespace(values={'research':{'status':'running'}},next=(),config={},
        tasks=(SimpleNamespace(name='write',result={'research':{}},error=None,interrupts=()),))
    result=_snapshot_resume_state(state)
    assert result['resumable'] and result['saved_result_nodes']==['write']


def test_failed_result_is_not_resumable():
    state=SimpleNamespace(values={'research':{'status':'running'}},next=(),config={},
        tasks=(SimpleNamespace(name='write',result={},error='失败',interrupts=()),))
    assert not _snapshot_resume_state(state)['resumable']
