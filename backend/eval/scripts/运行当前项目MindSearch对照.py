"""当前生产研究流程的独立评测进程；不改本地.env。"""
import asyncio
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'backend/eval/data/MindSearch与当前项目同题对照-20261120'
qid=int(sys.argv[1]);load_dotenv(ROOT/'backend/.env',override=False)
os.environ.update({'LLM_BASE_URL':f'http://127.0.0.1:8976/project/{qid}/v1','OPENAI_MODEL':'gpt-6.1-sol',
    'RESEARCH_SEARCH_PROVIDER':'bocha','RESEARCH_EVIDENCE_MODEL':'gpt-6.1-sol','LLM_FALLBACK_MODEL':'gpt-6.1-sol',
    'LANGFUSE_ENABLED':'false','RESEARCH_ALLOWED_DOMAINS':''})
for agent in ['ARCHITECT','SCOUT','DATA_ANALYST','CRITIC','WRITER','SUMMARY','WIZARD']:
    os.environ['LLM_MODEL_'+agent]='gpt-6.1-sol'
sys.path.insert(0,str(ROOT/'backend/app'));sys.path.insert(0,str(ROOT/'backend'))
from run_deepresearch_bench import benchmark_service,run_one

async def main():
    task=json.loads((OUT/'同题评测集.json').read_text())[qid-1]
    directory=OUT/'当前项目'/f'题目{qid}';directory.mkdir(parents=True,exist_ok=True)
    try:
        async with benchmark_service(2) as service:
            result=await run_one(service,task,'MindSearch同题对照','20261120',1200,False,directory)
        print(json.dumps({'id':qid,'meta':result['_meta']},ensure_ascii=False),flush=True)
    except Exception as exc:
        (directory/'启动错误.json').write_text(json.dumps({'error_type':type(exc).__name__,'error':str(exc)},ensure_ascii=False,indent=2))
        raise

if __name__=='__main__':asyncio.run(main())
