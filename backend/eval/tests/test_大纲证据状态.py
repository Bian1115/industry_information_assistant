"""真实原句绑定、幂等、章节隔离、档案授权与长文尾部机制测试。"""
import asyncio
from copy import deepcopy
import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'app'))
from service.deep_research_v2.outline_evidence import *
from service.deep_research_v2.writer_claims import bind_claim
from service.web_document import index_document,sentence_records


def material(text='2025年甲公司收入为10亿元。\n2025年乙公司收入为8亿元。'):
    source={'id':'source_1','url':'https://example.com/report','title':'报告','content':text,
            'extraction_status':'completed',**index_document(text,'https://example.com/report')}
    state={'_user_id':'u','session_id':'s','query':'比较公司收入','outline':[{'id':'a'},{'id':'b'}],
           'raw_sources':[source],'facts':[],'allowed_domains':[]}
    return state,source


def proposal(ids=None,sections=None):
    return {'content':'2025年甲公司收入10亿元','sentence_ids':ids or ['s000001'],
            'related_sections':sections or ['a'],'scope':{'year':2025}}


def add(state,source,p=None):
    return merge_proposals(state,source,[p or proposal()],sentence_records(source),{'extracted_at':'2026-11-16'})


def test_original_quotes_and_idempotence():
    state,source=material();assert add(state,source)==[];add(state,source,proposal(sections=['b']))
    assert len(state['facts'])==1
    fact=validated_facts(state)[0]
    assert fact['related_sections']==['a','b']
    assert fact['support_status']=='not_checked'
    assert fact['supporting_quotes'][0]['text']=='2025年甲公司收入为10亿元。'
    assert fact['source_url']==source['url']


@pytest.mark.parametrize('p',[proposal(ids=['s999999']),proposal(sections=['unknown'])])
def test_reject_fake_locations_and_sections(p):
    state,source=material();assert add(state,source,p);assert not state['facts']


def test_reject_state_quote_tampering():
    state,source=material();add(state,source);state['facts'][0]['supporting_quotes'][0]['text']='伪造'
    with pytest.raises(ValueError):validated_facts(state)


def test_writer_section_and_url_binding():
    state,source=material();add(state,source);ident=state['facts'][0]['id']
    claim={'claim':'收入','report_quote':'收入[来源](https://example.com/report)','evidence_ids':[ident]}
    assert bind_claim(claim,state,'a')['evidence']
    assert bind_claim(claim,state,'b')['binding_errors']==['evidence_wrong_section']
    claim['report_quote']='收入[来源](https://another.example/x)'
    assert not bind_claim(claim,state,'a')['evidence']


def test_snapshot_persist_and_authorize(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_SNAPSHOT_DIR',str(tmp_path))
    state,source=material();loc=save_snapshot(state,source)
    assert load_snapshot(state,loc)==source
    with pytest.raises(ValueError):load_snapshot({**state,'_user_id':'other'},loc)
    add(state,source);source.pop('content');source.pop('sentence_index')
    for p in tmp_path.rglob('*.json'):p.unlink()
    assert validated_facts(state) # 已内嵌的摘录不依赖快照仍存在


def test_long_body_tail_and_table():
    text=('正文背景资料。\n'*6000)+'单位：亿元\n|公司|2025年|\n|---|---|\n|甲|10|\n注：合并口径。'
    state,source=material(text);rows=sentence_records(source)
    target=next(r for r in rows if r['text']=='|甲|10|')
    add(state,source,proposal(ids=[target['id']]))
    excerpts=[q['text'] for q in state['facts'][0]['supporting_quotes']]
    assert '|公司|2025年|' in excerpts and '注：合并口径。' in excerpts and '单位：亿元' in excerpts


def test_no_temporary_rag_imports():
    root=Path(__file__).resolve().parents[2]/'app/service/deep_research_v2'
    assert not any('session_evidence_' in p.read_text() for p in root.rglob('*.py'))


def test_reader_complete_html_and_cache_version():
    from service.web_reader_service import WebReaderService,HTML_EXTRACTION_VERSION
    reader=WebReaderService();reader.max_chars=30000
    html='<html><body><article>'+''.join('<p>'+('研究正文重要资料'*40)+f'第{i}段。</p>' for i in range(120))+'<p>尾部关键事实：收入为100亿元。</p></article></body></html>'
    assert '尾部关键事实' in reader._extract_html(html,'https://example.com')['content']
    assert HTML_EXTRACTION_VERSION=='complete-body-v6'


def test_followup_reselects_after_outline_without_mutating_parent():
    state,source=material();add(state,source)
    parent=deepcopy(state['facts'])
    state['inherited_evidence_candidates']=deepcopy(parent);state['facts']=[]
    state['outline']=[{'id':'new','title':'新章节'}]
    class Agent:
        async def call_llm(self,*args,**kwargs):
            return json.dumps({'selections':[{'id':parent[0]['id'],'related_sections':['new'],'decision':'applicable','reason':'范围相同'}]})
    asyncio.run(remap_inherited_evidence(Agent(),state))
    assert state['facts'][0]['related_sections']==['new']
    assert parent[0]['related_sections']==['a']
    assert 'inherited_evidence_candidates' not in state


def test_extraction_full_page_and_token_batches(monkeypatch):
    from service import agent_context,qwen_token_counter
    class Counter:
        def count_messages(self,messages):return sum(len(m['content']) for m in messages)
    monkeypatch.setattr(qwen_token_counter,'get_qwen_token_counter',lambda:Counter())
    monkeypatch.setattr(agent_context,'scoped_input_budget',lambda *a:1600)
    state,source=material(''.join(f'第{i}项收入为{i}亿元。\n' for i in range(500)))
    class Agent:
        name='DeepScout'
        def __init__(self):self.seen=[]
        def _output_limit(self):return 16000
        def add_message(self,*a):pass
        async def call_llm(self,system,prompt,**kwargs):
            assert kwargs['model_override']=='qwen3.7-plus'
            rows=json.loads(prompt)['sentences'];self.seen.extend(r['id'] for r in rows)
            return json.dumps({'facts':[proposal(ids=[rows[-1]['id']])]})
    agent=Agent();asyncio.run(extract_source(agent,state,source))
    assert set(agent.seen)=={r['id'] for r in sentence_records(source)}
    assert len(state['evidence_extraction_metrics'])>1
    assert source['extraction_status']=='completed'
    monkeypatch.setattr(agent_context,'scoped_input_budget',lambda *a:1000000)
    state,source=material();agent=Agent();asyncio.run(extract_source(agent,state,source))
    assert len(state['evidence_extraction_metrics'])==1


def test_snapshot_same_document_different_run_is_immutable(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_SNAPSHOT_DIR',str(tmp_path))
    from service.deep_research_v2.outline_evidence import _save_snapshot
    state,source=material();state['_task_id']='first';first=_save_snapshot(state,source)
    state['_task_id']='second';second=_save_snapshot(state,source)
    assert first['sha256']!=second['sha256']
    assert load_snapshot(state,first)==source==load_snapshot(state,second)


@pytest.mark.asyncio
async def test_submitted_extraction_batch_is_reused_after_node_failure():
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import InMemorySaver
    from typing import TypedDict
    from service.deep_research_v2.outline_evidence import extract_source
    class State(TypedDict):
        result: str
    state, source = material()
    class Agent:
        name = 'DeepScout'
        calls=0
        def _output_limit(self): return 100
        def add_message(self, *args): pass
        async def call_llm(self,*args,**kwargs):
            self.calls += 1
            return json.dumps({'facts':[proposal()]})
    agent=Agent(); fail=True
    async def node(_):
        await extract_source(agent, state, source)
        if fail: raise RuntimeError('提交批次后模拟中断')
        return {'result': state['facts'][0]['content']}
    builder=StateGraph(State); builder.add_node('extract',node);builder.add_edge(START,'extract');builder.add_edge('extract',END)
    graph=builder.compile(checkpointer=InMemorySaver());config={'configurable':{'thread_id':'batch-resume'}}
    with pytest.raises(RuntimeError):await graph.ainvoke({'result':''},config)
    fail=False
    result=await graph.ainvoke(None,config)
    assert result['result']==proposal()['content']
    assert agent.calls==1


@pytest.mark.asyncio
async def test_parallel_chapters_merge_sources_without_overwriting():
    from service.deep_research_v2.agents.scout import DeepScout
    from service.web_reader_service import WebReadResult
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import logging
    scout=DeepScout.__new__(DeepScout)
    scout.name='DeepScout';scout.logger=logging.getLogger('test.parallel.evidence')
    async def read(items, **kwargs):
        await asyncio.sleep(0)
        return [WebReadResult(url=i['url'],final_url=i['url'],content=('真实研究正文。'*100)+i['url'],
                fetch_status='success',extractor='fixture') for i in items]
    scout.web_reader=SimpleNamespace(read_many=read)
    scout.call_llm=AsyncMock(return_value=json.dumps({'facts':[proposal(sections=['a','b'])]}))
    state={'session_id':'parallel-fixture','raw_sources':[],'facts':[],'outline':[{'id':'a'},{'id':'b'}],'allowed_domains':[]}
    await asyncio.gather(*(scout._enrich_results_with_full_text(state,[{'url':f'https://example.com/{section}','title':'研究正文'}],section_id=section,limit=1) for section in ('a','b')))
    assert len(state['raw_sources'])==len(state['facts'])==2
    assert len(validated_facts(state))==2
    assert all('content' not in s and 'sentence_index' not in s for s in state['raw_sources'])
