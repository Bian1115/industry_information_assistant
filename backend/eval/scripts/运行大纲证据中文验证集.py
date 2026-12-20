"""新版中文验证：固定30题，生产图采集，独立逐细则双裁判；不比较旧方案。"""
import argparse
import asyncio
import dataclasses
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BACKEND=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(BACKEND),str(BACKEND/'app')]
from dotenv import load_dotenv
load_dotenv(BACKEND/'.env')
from eval.scripts.采集通用研究评测集 import export_database, save, freeze_code


async def collect(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    path=args.dataset/'验证题目.jsonl'
    tasks=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if args.ids:tasks=[t for t in tasks if str(t['id']) in args.ids.split(',')]
    os.environ.update(EVAL_TRACE_ENABLED='true',EVAL_TRACE_LOCAL_FILE=str(out/'完整过程埋点.jsonl'),
                      EVAL_TRACE_PAYLOAD_CHARS='10000000',EVAL_TRACE_QUEUE_SIZE='10000',RESEARCH_ALLOWED_DOMAINS='')
    from config.llm_config import get_config
    from service.context_policy import selected_policy
    from service.deep_research_v2.graph import graph_config
    from eval.scripts.run_deepresearch_bench import benchmark_service,run_one
    from eval.runtime import tracer
    from eval.runtime.langfuse_tracing import flush_langfuse
    config=get_config()
    reportfile=out/'报告与运行结果.jsonl'
    if reportfile.exists():raise RuntimeError('输出目录已有报告，禁止覆盖评测历史')
    save(out/'运行配置.json',{'date':datetime.now().isoformat(),'dataset':str(args.dataset),
        'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'question_ids':[t['id'] for t in tasks],
        'agents':dataclasses.asdict(config.agents),'research':dataclasses.asdict(config.research),
        'extraction_model':os.getenv('RESEARCH_EVIDENCE_MODEL','qwen3.7-plus'),'context_policy':selected_policy().snapshot(),
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=BACKEND).decode().strip(),
        'git_dirty':bool(subprocess.check_output(['git','diff','--name-only'],cwd=BACKEND).strip()),
        'timeout':args.timeout,'concurrency':args.concurrency,'langfuse_enabled':os.getenv('LANGFUSE_ENABLED'),'comparison':'新版独立验证，无旧版基线'})
    freeze_code(out)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');records=[]
    async with benchmark_service(config.research.max_iterations) as service:
        semaphore=asyncio.Semaphore(args.concurrency)
        async def execute_task(task):
            async with semaphore:
                dest=out/f"题目{task['id']}"
                print('开始题目',task['id'],flush=True)
                record=await run_one(service,task,'大纲证据新版',stamp,args.timeout,False,artifact_dir=dest)
                records.append(record)
                with reportfile.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
                await asyncio.to_thread(tracer._queue.join)
                try:
                    await asyncio.to_thread(export_database,record['_meta'],dest)
                    snapshot=await service.checkpointer.aget_tuple(graph_config(record['_meta']['research_run_id']))
                    if snapshot:save(dest/'最终检查点.json',snapshot.checkpoint)
                except Exception as exc:save(dest/'归档错误.json',{'type':type(exc).__name__})
                save(out/'采集进度.json',{'attempted':len(records),'total':len(tasks),'completed':sum(bool(r['article']) for r in records)})
                print('题目完成',task['id'],'报告字符',len(record['article']),'错误',record['_meta'].get('error'),flush=True)
        await asyncio.gather(*(execute_task(task) for task in tasks))
    flush_langfuse()
    save(out/'采集完成.json',{'attempted':len(records),'completed':sum(bool(r['article']) for r in records)})


def score(args):
    from eval import 报告双裁判 as judge
    out=args.output.resolve();config=judge.configuration();common=judge.common_prompt()
    tasks=judge.load_tasks(args.dataset,out/'报告与运行结果.jsonl')
    if args.ids:tasks=[t for t in tasks if str(t['id']) in args.ids.split(',')]
    save(out/'裁判配置.json',config);save(out/'裁判冻结输入.json',tasks)
    (out/'裁判提示词.txt').write_text(common)
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task in tasks:
            packets=[]
            if task['generation_status']=='completed':
                futures=[pool.submit(judge.grade_once,task,p,n,common,config,out/'逐细则评分') for p in judge.PROVIDERS for n in (1,2)]
                packets=[f.result() for f in futures]
            results.append(judge.aggregate(task,packets));save(out/'评分汇总.json',results)
            print('评分完成',task['id'],results[-1]['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=Path('/Users/bxy/Desktop/DeepResearch验证集'))
    p.add_argument('--concurrency',type=int,default=4);p.add_argument('--ids');p.add_argument('--timeout',type=int,default=0,help='单题超时秒数，0 表示不限时（默认）');p.add_argument('--score-only',action='store_true')
    args=p.parse_args()
    if args.score_only:score(args)
    else:asyncio.run(collect(args))
