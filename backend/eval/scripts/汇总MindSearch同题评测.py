"""保留失败口径，不把无报告当成零分报告，也不据此排名。"""
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'backend/eval/data/MindSearch与当前项目同题对照-20261120'

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

def main():
    summary=[]
    for system in ['MindSearch','当前项目']:
        for qid in [1,2,3]:
            d=OUT/system/f'题目{qid}'
            f=d/'运行结果.json'
            record=json.loads(f.read_text()) if f.exists() else {}
            meta=record.get('_meta',{})
            row={'system':system,'id':qid,'status':record.get('status') or ('failed' if meta.get('error') else 'completed' if record else 'running'),
                 'error':record.get('error') or meta.get('error'),'duration_s':record.get('duration_s') or meta.get('duration_s'),
                 'article_chars':len(record.get('article','')),'report_quality_score':None}
            model_records=[json.loads(f.read_text()) for f in (d/'模型请求').glob('*.json')]
            row['recorded_model_requests']=len(model_records)
            row['model_successes']=sum(x.get('http_status')==200 for x in model_records)
            row['response_models']=sorted({x.get('raw_response',{}).get('model') for x in model_records if x.get('raw_response',{}).get('model')})
            row['reported_model_tokens']=sum((x.get('raw_response',{}).get('usage') or {}).get('total_tokens',0) for x in model_records)
            if system=='MindSearch':
                searches=lines(d/'博查原始搜索.jsonl');reads=lines(d/'网页读取.jsonl')
                row.update(search_http_requests=len(searches),search_successes=sum(x.get('http_status')==200 for x in searches),
                           read_attempts=len(reads),fetch_successes=sum(bool(x.get('success')) for x in reads),
                           read_errors=[{'url':x['url'],'message':x['content'][:250]} for x in reads if not x['success']])
            else:
                f=d/'读取与规划诊断.json';diag=json.loads(f.read_text()) if f.exists() else {}
                reads=diag.get('web_reader_attempts') or []
                row.update(logical_searches=(diag.get('search_budget') or {}).get('used'),read_attempts=len(reads),
                           fetch_successes=sum(x.get('fetch_status')=='success' for x in reads),
                           failure_categories=dict(collections.Counter(x.get('failure_category') for x in reads)))
            summary.append(row)
    (OUT/'六项运行指标汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (ROOT/'backend/eval/scripts').glob('*MindSearch*.py')}
    (OUT/'评测脚本校验摘要.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
