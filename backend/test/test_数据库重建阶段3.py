"""阶段 3 离线契约检查；不建连接，不调用模型。"""
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4
import json

import pytest
from pydantic import ValidationError

from core.time_utils import utc_now
from models import TaskEvent, ChatSession
from service.research_events import TaskLease, TaskLeaseLost, make_research_event, validate_task_lease, ResearchEventEnvelope
from eval.runtime import tracer, local_trace, langfuse_tracing


def test_event_identity_is_required_and_unique_within_task():
    table = TaskEvent.__table__
    column = table.c.intent_id
    assert not column.nullable and column.default is None and column.server_default is None
    constraint = next(c for c in table.constraints if c.name == 'uq_task_events_task_intent')
    assert list(constraint.columns.keys()) == ['task_id','intent_id']
    assert table.c.payload.server_default is None


def test_only_synchronous_summary_states_remain():
    assert 'semantic_context_last_error' not in ChatSession.__table__.columns
    constraint = next(c for c in ChatSession.__table__.constraints if c.name == 'ck_chat_sessions_summary_status')
    assert str(constraint.sqltext) == "semantic_context_status IN ('empty', 'ready')"


def test_event_wire_and_object_mapping_have_no_legacy_envelope():
    from service.deep_research_v2.研究流式输出 import DisplayItem
    from dataclasses import replace

    identifiers = {'task_id': str(uuid4()), 'seq': 1, 'intent_id': str(uuid4())}
    state = {'_task_id': identifiers['task_id'], '_node': 'write' * 80, 'iteration': 2, '_attempt': 3}
    stage = DisplayItem.stage(state, identifiers['task_id'], state['_node'])
    chapter = replace(stage.child('section', '章节' * 200), attempt=3)
    raw = chapter.event('item_completed', section_id='章节' * 200, content='报告')
    event = make_research_event(raw, **identifiers)
    node = make_research_event(stage.event('item_started'), **identifiers)
    assert event.item_type == 'section' and event.attempt == 3
    assert event.item_id.startswith('section:') and len(event.item_id) <= 128
    assert event.parent_item_id == node.item_id and len(node.item_id) <= 128
    assert event.item_id == make_research_event(raw, **identifiers).item_id
    assert event.item_id != make_research_event(replace(chapter, attempt=4).event('item_completed'),
                                               **identifiers).item_id
    wire = event.to_wire()
    assert not {'version','type','data','run_id','event_id'} & wire.keys()
    with pytest.raises(ValidationError):
        ResearchEventEnvelope(**wire, run_id='旧编号')


@pytest.mark.parametrize('field,value', [('fencing_token',2),('status','completed'),('session_id',uuid4()),('user_id',uuid4())])
def test_lease_rejects_changed_identity_and_fence(field,value):
    now = utc_now()
    tid,sid,uid = uuid4(),uuid4(),uuid4()
    task = SimpleNamespace(id=tid,session_id=sid,user_id=uid,owner_id='执行者',fencing_token=1,status='running',lease_until=now+timedelta(seconds=60))
    lease = TaskLease(str(tid),str(sid),'执行者',1,task.lease_until,str(uid))
    db = SimpleNamespace(scalar=lambda query: now)
    assert validate_task_lease(db,task,lease) == now
    setattr(task,field,value)
    with pytest.raises(TaskLeaseLost): validate_task_lease(db,task,lease)


def test_expiry_uses_database_clock_after_lock():
    now = utc_now()
    tid,sid,uid = uuid4(),uuid4(),uuid4()
    task = SimpleNamespace(id=tid,session_id=sid,user_id=uid,owner_id='执行者',fencing_token=1,status='running',lease_until=now)
    lease = TaskLease(str(tid),str(sid),'执行者',1,now+timedelta(hours=1),str(uid))
    assert validate_task_lease(SimpleNamespace(scalar=lambda query:now),task,lease) == now
    task.owner_id = "不同owner"
    assert validate_task_lease(SimpleNamespace(scalar=lambda query:now),task,lease) == now


def test_trace_captures_task_before_queue_and_does_not_write_preprocessing(monkeypatch):
    rows, exports = [], []
    monkeypatch.setattr(tracer,'TRACE_ENABLED',True)
    monkeypatch.setattr(tracer,'_enqueue',rows.append)
    monkeypatch.setattr(tracer,'record_generation',lambda *args,**kwargs:exports.append(kwargs))
    with tracer.trace_context(session_id=str(uuid4())):
        tracer.record_llm_call('预处理','fake')
    assert rows == []
    task_id = uuid4()
    from 阶段4测试数据 import claimed
    from service.任务执行上下文 import bind_execution
    _, execution = claimed(task_id=task_id)
    with bind_execution(execution), tracer.trace_context(session_id=str(uuid4()),task_id=str(task_id)):
        tracer.record_llm_call('DeepScout','fake',output='{}',defer_parse=True)
    tracer.attach_parse_result(True,'json')
    assert len(rows) == 1 and rows[0]['task_id'] == task_id and rows[0]['parse_ok'] is True
    assert not {'session_id','user_id','query','run_id'} & rows[0].keys()
    assert exports == [{'task_id':str(task_id)}]


def test_local_observation_inherits_task_metadata(tmp_path,monkeypatch):
    path = tmp_path/'完整追踪.jsonl'
    monkeypatch.setenv('EVAL_TRACE_LOCAL_FILE',str(path))
    task_id = str(uuid4())
    parent = local_trace.LocalObservation('Scout',task_id=task_id,session_id='会话')
    child = local_trace.LocalObservation('网页读取')
    child.close(); parent.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(r['task_id'] == task_id and 'run_id' not in r for r in rows)
    assert rows[1]['parent_id'] == rows[0]['observation_id']


def test_test_database_guard_rejects_main_database_before_connection(monkeypatch):
    from conftest import validate_test_database
    monkeypatch.setenv('STAGE3_POSTGRES','1')
    with pytest.raises(RuntimeError,match='禁止主库'):
        validate_test_database('postgresql://localhost/industry_assistant')
    validate_test_database('postgresql://localhost/industry_assistant_重建开发')
    validate_test_database('postgresql://localhost/阶段3验收_'+uuid4().hex)


def test_expired_owner_cannot_publish_terminal_status(monkeypatch):
    from unittest.mock import MagicMock
    from service import research_events
    now = utc_now()
    tid,sid,uid = map(str,(uuid4(),uuid4(),uuid4()))
    task = SimpleNamespace(id=tid,session_id=sid,user_id=uid,owner_id='执行者',fencing_token=1,status='running',lease_until=now-timedelta(seconds=1))
    lease = TaskLease(tid,sid,'执行者',1,now+timedelta(seconds=60),uid)
    db = MagicMock(); db.__enter__.return_value = db; db.scalar.return_value = now
    monkeypatch.setattr('core.database.SessionLocal',lambda:db)
    monkeypatch.setattr(research_events,'lock_task',lambda *args:task)
    assert research_events.release_task_lease(lease)
    assert task.lease_until is None and task.owner_id is None and task.status == 'queued'
    task.fencing_token += 1
    assert not research_events.release_task_lease(lease)
