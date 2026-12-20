"""MindSearch原生流程评测；只新增Sol与博查适配和过程记录。"""
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
import httpx
from dotenv import dotenv_values

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'backend/eval/data/MindSearch与当前项目同题对照-20261120'
sys.path.insert(0,'/Users/bxy/projects/MindSearch')
import lagent.actions.web_browser as wb
from lagent.llms import GPTAPI
from lagent.schema import ModelStatusCode
import mindsearch.agent as factory

qid=int(sys.argv[1])
task=json.loads((OUT/'同题评测集.json').read_text())[qid-1]
directory=OUT/'MindSearch'/f'题目{qid}';directory.mkdir(parents=True,exist_ok=True)
env=dotenv_values(ROOT/'backend/.env')
lock=threading.Lock()

def record(name,value):
    with lock:
        with (directory/name).open('a') as f: f.write(json.dumps(value,ensure_ascii=False,default=str)+'\n')

class SolAPI(GPTAPI):
    def stream_chat(self, inputs, **kwargs):
        messages=self.template_parser._prompt2api(inputs)
        for attempt in range(3):
            with httpx.Client(timeout=330,trust_env=False) as client:
                r=client.post(f'http://127.0.0.1:8976/mindsearch/{qid}/v1/chat/completions',
                    json={'model':'gpt-6.1-sol','messages':messages,'max_tokens':16384})
            if r.status_code not in (429,500,502,503,504) or attempt==2: break
            time.sleep(1)
        r.raise_for_status();body=r.json()
        if body['choices'][0]['finish_reason']!='stop': raise RuntimeError('模型输出未完整完成')
        yield ModelStatusCode.END,body['choices'][0]['message']['content'],None

class BochaSearch(wb.BaseSearch):
    def __init__(self, api_key=None, topk=6, black_list=None, **kwargs):
        super().__init__(topk,black_list or [])
    def search(self,query,max_retry=1):
        payload={'query':query,'freshness':'noLimit','summary':True,'count':10}
        started=time.monotonic();data={'query':query,'request':payload}
        try:
            with httpx.Client(timeout=45) as client:
                r=client.post('https://api.bocha.cn/v1/web-search',json=payload,
                    headers={'Authorization':'Bearer '+env['BOCHA_API_KEY']})
            raw=r.json();data.update(http_status=r.status_code,raw_response=raw)
            r.raise_for_status()
            if raw.get('code')!=200: raise RuntimeError('博查响应错误')
            pages=(raw.get('data') or {}).get('webPages',{}).get('value',[])
            # 沿用MindSearch底层搜索器的黑名单与PDF过滤规则。
            filtered=self._filter_results([(p['url'],p.get('summary') or p.get('snippet',''),p.get('name','')) for p in pages])
            data['filtered_results']=filtered
            return filtered
        except Exception as exc:
            data['error_type']=type(exc).__name__;raise
        finally:
            data['duration_s']=time.monotonic()-started;record('博查原始搜索.jsonl',data)

wb.BochaSearch=BochaSearch
original_fetch=wb.ContentFetcher.fetch
def fetch(self,url):
    started=time.monotonic();result=original_fetch(self,url)
    record('网页读取.jsonl',{'url':url,'success':result[0],'content':result[1],'duration_s':time.monotonic()-started})
    return result
wb.ContentFetcher.fetch=fetch
factory.llm_factory.gpt61_sol={'type':SolAPI,'model_type':'gpt-6.1-sol','key':'local-evaluation'}
# 原仓库部分样例漏掉解析器强制要求的换行；修正样例以遵循唯一现有协议，
# 不增加另一种解析格式，也不改变搜索规划或选择策略。
for name in ['GRAPH_PROMPT_CN','searcher_system_prompt_cn']:
    text=getattr(factory,name)
    for marker in ['<|action_start|><|interpreter|>','<|action_start|><|plugin|>']:
        text=text.replace(marker+'```',marker+'\n```').replace(marker+'{{',marker+'\n{{')
    setattr(factory,name,text)
factory.GRAPH_PROMPT_CN += '\n执行器的接口约束：WebSearchGraph实例变量必须命名为graph（不能用g等其他名称），因为执行器只从graph变量读取结果。每轮只能输出一个工具调用代码块，输出后等待执行结果；不要自行编造工具返回内容。\n'
started=time.monotonic();result={'task':task,'status':'running'}
try:
    agent=factory.init_agent(lang='cn',model_format='gpt61_sol',search_engine='BochaSearch',use_async=False)
    last=None
    for message in agent(task['prompt']):
        last=message
        record('研究轨迹.jsonl',message.model_dump())
    if last is None: raise RuntimeError('没有最终输出')
    if not (directory/'博查原始搜索.jsonl').exists() or '<|action_start|>' in last.content:
        result['unfinished_output']=last.content
        raise RuntimeError('未形成经过实际搜索的最终报告')
    result.update(status='completed',article=last.content,final_message=last.model_dump())
    (directory/'研究报告.md').write_text(last.content)
except Exception as exc:
    result.update(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
finally:
    result['duration_s']=time.monotonic()-started
    (directory/'运行结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str))
    print(json.dumps({'id':qid,'status':result['status'],'duration_s':result['duration_s'],'error':result.get('error')},ensure_ascii=False),flush=True)
