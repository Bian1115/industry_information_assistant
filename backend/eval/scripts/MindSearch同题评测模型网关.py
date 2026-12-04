"""评测进程专用：将两个项目的文本对话请求交给同一个Responses模型。"""
import json
import time
import uuid
from pathlib import Path
import httpx
from dotenv import dotenv_values
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'backend/eval/data/MindSearch与当前项目同题对照-20261120'
secrets = dotenv_values(ROOT/'backend/.env.eval-judges')
app = FastAPI()

@app.post('/{system}/{qid}/v1/chat/completions')
async def completion(system: str, qid: str, request: Request):
    if system not in ('mindsearch','project') or qid not in ('1','2','3'):
        return JSONResponse({'error':{'message':'未知评测分组'}},status_code=400)
    incoming=await request.json()
    if incoming.get('model')!='gpt-6.1-sol' or incoming.get('tools') or incoming.get('stream'):
        return JSONResponse({'error':{'message':'评测只接受指定模型的非流式文本请求'}},status_code=400)
    # 预留推理输出空间，避免沿用旧模型的低上限而只产生推理、没有答案。
    limit=max(16384,min(60000,incoming.get('max_tokens',incoming.get('max_completion_tokens',16384))))
    messages=[{'role':m['role'],'content':m['content']} for m in incoming['messages']]
    payload={'model':'gpt-6.1-sol','input':messages,'reasoning':{'effort':'medium'},
             'max_output_tokens':limit,'store':False}
    if incoming.get('response_format',{}).get('type')=='json_object':
        payload['text']={'format':{'type':'json_object'}}
    ident=uuid.uuid4().hex; started=time.monotonic()
    record={'incoming_request':incoming,'effective_request':payload,'system':system,'question':qid}
    directory=OUT/('MindSearch' if system=='mindsearch' else '当前项目')/f'题目{qid}'/'模型请求'
    directory.mkdir(parents=True,exist_ok=True)
    try:
        async with httpx.AsyncClient(proxy=secrets.get('EVAL_GPT_PROXY') or None,trust_env=False,timeout=300) as client:
            r=await client.post(secrets['EVAL_GPT_BASE_URL'].rstrip('/')+'/responses',
                headers={'Authorization':'Bearer '+secrets['EVAL_GPT_API_KEY']},json=payload)
        body=r.json();record.update(http_status=r.status_code,raw_response=body)
        if r.status_code!=200: return JSONResponse(body,status_code=r.status_code)
        answer=''.join(part.get('text','') for item in body.get('output',[]) if item.get('type')=='message'
                       for part in item.get('content',[]) if part.get('type')=='output_text')
        usage=body.get('usage') or {}
        return {'id':body['id'],'object':'chat.completion','created':int(time.time()),'model':body['model'],
            'choices':[{'index':0,'message':{'role':'assistant','content':answer},
                        'finish_reason':'stop' if body.get('status')=='completed' else 'length'}],
            'usage':{'prompt_tokens':usage.get('input_tokens',0),'completion_tokens':usage.get('output_tokens',0),
                     'total_tokens':usage.get('total_tokens',0)}}
    except Exception as exc:
        record['error_type']=type(exc).__name__
        return JSONResponse({'error':{'message':type(exc).__name__}},status_code=502)
    finally:
        record['duration_s']=round(time.monotonic()-started,3)
        (directory/f'请求-{ident}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
        print(system,qid,record.get('http_status',record.get('error_type')),record['duration_s'],flush=True)

if __name__=='__main__': uvicorn.run(app,host='127.0.0.1',port=8976,log_level='warning')
