"""固定查询的直接搜索配对；密钥由终端隐藏输入，不保存认证信息。"""
import asyncio
import getpass
import json
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend/app'))
from dotenv import load_dotenv
from service.aliyun_search_mcp import AliyunSearchMCP
import httpx

CASES = [
    ('统计原文', '国家统计局 2025年 国内生产总值 最终核实', '须匹配2025年度GDP及核算状态，不能把2024或2025预期目标当答案'),
    ('统计原文', '2024年全国科技经费投入统计公报 研究与试验发展', '2024年科技经费统计公报或直接报道其数据'),
    ('政策原文', '国务院 关于深入实施 人工智能+ 行动的意见 2025', '该项国务院意见原文或直接解读'),
    ('政策原文', '生成式人工智能服务管理暂行办法 原文', '该办法正式文本，区分草案和其他办法'),
    ('产业数据', '中国汽车工业协会 2025年 新能源汽车 产销量', '2025全年新能源汽车产销，区分月度、预测与全年实绩'),
    ('产业数据', '宁德时代 2024年 年度报告 研发费用', '2024年年报或直接给出当年研发费用的报道'),
    ('技术长尾', '时间序列 非线性传感器校准 神经网络 研究', '神经网络用于时序或非线性传感器校准的研究，不是泛泛时间序列预测'),
    ('技术长尾', '饮用水处理 膜污染 人工智能 预测 研究', 'AI预测饮用水或水处理膜污染的研究，非普通膜过滤介绍'),
    ('英文论文', 'Retrieval Augmented Generation for Knowledge Intensive NLP Tasks paper', '原始RAG论文或直接介绍该论文的内容'),
    ('英文论文', 'Lost in the Middle How Language Models Use Long Contexts paper', '同名论文或直接介绍其长上下文位置效应的内容'),
    ('医学证据', 'large language models clinical diagnosis randomized trial physician GPT-4 2024', '2024年GPT-4对医生诊断表现的随机试验，非普通医学LLM综述'),
    ('医学证据', 'WHO ethics governance large multimodal models health 2024 guidance', 'WHO 2024健康领域大型多模态模型伦理治理指南'),
]

async def main():
    key = getpass.getpass('豆包搜索密钥（隐藏输入）: ')
    load_dotenv(ROOT / 'backend/.env', override=False)
    ali = AliyunSearchMCP(os.getenv('ALIYUN_SEARCH_MCP_API_KEY') or os.getenv('DASHSCOPE_API_KEY', ''), timeout_seconds=45)
    now = datetime.now(ZoneInfo('Asia/Singapore'))
    out = ROOT / 'backend/eval/data' / f'豆包与阿里搜索配对实测-{now:%Y%m%d-%H%M%S}'
    out.mkdir(parents=True, exist_ok=False)
    config = {'date': now.isoformat(), 'cases': CASES, 'count': 10, 'review_k': 5, 'seed': 42,
              'cache': False, 'repeat': 1, 'timeout_seconds': 45,
              'scope': '直接供应商搜索，不运行研究模型、不抓取正文',
              'doubao_endpoint': 'https://open.feedcoopapi.com/search_api/web_search',
              'doubao_filter': {'NeedContent': False, 'NeedUrl': True},
              'rubric': '标题和摘要可见相关性：2直接匹配全部关键条件；1主题相关但缺关键条件；0无关。来源等级另判，不用域名替代相关性。缺失位置算0。'}
    (out/'评测配置与查询.json').write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print('RESULT_DIR=' + str(out), flush=True)
    rng = random.Random(42)
    blocked = set()
    for i, (category, query, criterion) in enumerate(CASES, 1):
        order = ['doubao', 'aliyun']; rng.shuffle(order)
        for provider in order:
            if provider in blocked:
                continue
            row = {'id': i, 'category': category, 'query': query, 'provider': provider, 'results': [], 'status': 'ok'}
            start = time.perf_counter()
            try:
                if provider == 'aliyun':
                    row['results'] = await ali.search(query, 10)
                    row['diagnostics'] = ali.last_call
                else:
                    payload = {'Query': query, 'SearchType': 'web', 'Count': 10,
                               'Filter': {'NeedContent': False, 'NeedUrl': True},
                               'QueryControl': {'QueryRewrite': False}}
                    async with httpx.AsyncClient(timeout=45, follow_redirects=False) as client:
                        r = await client.post(config['doubao_endpoint'], headers={'Authorization': 'Bearer '+key}, json=payload)
                    row['request'] = payload
                    row['http_status'] = r.status_code
                    raw = r.json(); row['raw_response'] = raw
                    if r.status_code != 200 or raw.get('ResponseMetadata', {}).get('Error'):
                        row['status'] = 'error'
                        blocked.add(provider)
                    else:
                        pages = (raw.get('Result') or {}).get('WebResults', [])
                        seen = set()
                        for rank, page in enumerate(pages, 1):
                            url = page.get('Url') or ''
                            if not url or url in seen: continue
                            seen.add(url)
                            row['results'].append({'url': url, 'title': page.get('Title', ''),
                                'summary': page.get('Summary') or page.get('Snippet') or '', 'rank': rank})
                        row['upstream_count'] = len(pages)
                if provider == 'aliyun' and not row['results']: row['status'] = 'empty'
            except Exception as exc:
                row['status'] = 'error'; row['error_type'] = type(exc).__name__
                if provider == 'aliyun': row['diagnostics'] = ali.last_call
            row['duration_ms'] = round((time.perf_counter()-start)*1000, 2)
            # 对整个响应做密钥替换，避免供应商异常回显认证信息。
            serialized = json.dumps(row, ensure_ascii=False).replace(key, '[REDACTED]')
            with (out/'逐次原始结果.jsonl').open('a') as f: f.write(serialized+'\n')
            print(f'{i} {provider}: {row["status"]}, {len(row["results"])}条, {row["duration_ms"]}ms', flush=True)
            if blocked:
                print('供应商返回拒绝，停止该供应商后续请求；保留原始错误。', flush=True)
        if blocked: break

if __name__ == '__main__':
    asyncio.run(main())
