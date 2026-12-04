"""按已导出的逐请求usage和2026-11-17官方目录价核算；无外部模型调用。"""
import collections
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'backend/eval/data'
NOW = datetime.now(ZoneInfo('Asia/Singapore'))
OUT = BASE / ('阿里MCP单题成本核算-' + NOW.strftime('%Y%m%d-%H%M%S'))
RUNS = [('旧轮', BASE/'阿里MCP中文验证集-20261117-145121'),
        ('续跑', BASE/'阿里MCP取消搜索阶段限时续跑-20261117-155721')]
# 每百万token人民币目录价；先按单次请求输入长度选择档位。
PRICES = {
    'qwen-plus': [(128000, .8, 2, 8, .16), (256000, 2.4, 20, 24, .48),
                  (1000000, 4.8, 48, 64, .96)],
    'qwen3.7-plus': [(256000, 2, 8, 8, .4), (1000000, 6, 24, 24, 1.2)],
}


def dump(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def totals(rows):
    sums = {key: sum(r[key] for r in rows) for key in (
        'input_tokens', 'output_tokens', 'cached_tokens', 'reasoning_tokens',
        'model_list_cny', 'model_cache_adjusted_cny', 'summary_list_cny',
        'usage_calls', 'missing_usage_requests', 'search_ok', 'search_issued',
        'search_unknown_status')}
    sums['attempts'] = len(rows)
    sums['delivered'] = sum(r['status']=='delivered' for r in rows)
    sums['model_list_mean_cny'] = sums['model_list_cny']/len(rows) if rows else None
    sums['model_cache_adjusted_mean_cny'] = sums['model_cache_adjusted_cny']/len(rows) if rows else None
    values = [r['model_cache_adjusted_cny'] for r in rows]
    sums['model_cache_adjusted_min_cny'] = min(values) if values else None
    sums['model_cache_adjusted_max_cny'] = max(values) if values else None
    sums['model_cache_adjusted_median_cny'] = statistics.median(values) if values else None
    # 仅作普通联网搜索MCP单价的条件场景，不冒充EnhancedSearch已确认价格。
    sums['search_scenario_at_ordinary_mcp_rate_cny'] = sums['search_ok'] * .029
    sums['combined_scenario_mean_cny'] = (sums['model_cache_adjusted_cny'] + sums['search_scenario_at_ordinary_mcp_rate_cny'])/len(rows) if rows else None
    return sums


def main():
    OUT.mkdir()
    questions, calls, search_details, judges, hashes = [], [], [], [], {}
    summary_matched = summary_total = 0
    unmatched_summaries = []
    for cohort, run in RUNS:
        result_file = run/'报告与运行结果.jsonl'
        terminal = {str(r['id']): r for r in map(json.loads, result_file.read_text().splitlines())}
        spans = {}
        for line in (run/'完整过程埋点.jsonl').open():
            r = json.loads(line)
            if r.get('name') != 'AliyunMCP.call':
                continue
            s = spans.setdefault(r['observation_id'], {'observation_id':r['observation_id'], 'cohort':cohort})
            for key in ('session_id', 'run_id'):
                if r.get(key): s[key] = r[key]
            output = r.get('output')
            if isinstance(output, dict):
                s.update({key: output[key] for key in ('status', 'search_tool_calls', 'cache_hit', 'error_type') if key in output})
        search_details.extend(spans.values())
        for folder in sorted(run.glob('题目*'), key=lambda p:int(p.name[2:])):
            qid = folder.name[2:]
            history_path = folder/'智能体原始历史.json'
            history = json.loads(history_path.read_text())
            hashes[str(history_path)] = hashlib.sha256(history_path.read_bytes()).hexdigest()
            requests = {(r['call_id'],r['payload'].get('attempt',1)):r for r in history if r['kind']=='llm_request'}
            usage_rows = [r for r in history if r['kind']=='llm_usage']
            usages = {(r['call_id'],r['payload'].get('attempt',1)):r for r in usage_rows}
            assert len(usages)==len(usage_rows), '存在重复usage，需人工核对'
            summary_ids = {r['payload']['call_id'] for r in history if r['kind']=='summary_stage_end'}
            summary_total += len(summary_ids)
            summary_matched += len(summary_ids & {key[0] for key in usages})
            unmatched_summaries.extend({'cohort':cohort,'question_id':int(qid),'call_id':call_id,
                'has_request_record':call_id in {key[0] for key in requests}} for call_id in summary_ids-{key[0] for key in usages})
            record = terminal.get(qid)
            state = json.loads((folder/'运行身份.json').read_text())
            session = (record or {}).get('_meta',{}).get('session_id')
            if not session:
                session = state.get('session_id')
            assert session, (folder, '缺少会话ID')
            q = {'cohort':cohort,'question_id':int(qid),'session_id':session,'history_path':str(history_path),
                 'status':'cancelled_for_switch' if record is None else 'delivered' if record.get('article') else 'failed',
                 'duration_s':(record or {}).get('_meta',{}).get('duration_s'),
                 'input_tokens':0,'output_tokens':0,'cached_tokens':0,'reasoning_tokens':0,
                 'model_list_cny':0.,'model_cache_adjusted_cny':0.,'summary_list_cny':0.,
                 'usage_calls':len(usages),'missing_usage_requests':len(requests.keys()-usages.keys()),
                 'missing_usage_call_ids':[{'call_id':c,'attempt':a} for c,a in sorted(requests.keys()-usages.keys())],
                 'search_ok':0,'search_issued':0,'search_unknown_status':0}
            for key,r in usages.items():
                p = r['payload']; u = p['usage']; model = p['model']
                inp,out = u.get('prompt_tokens'),u.get('completion_tokens')
                cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
                reasoning = (u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
                assert all(type(v) is int and v>=0 for v in (inp,out,cached,reasoning))
                assert cached<=inp and reasoning<=out
                options=requests.get(key,{}).get('payload',{}).get('request',{})
                thinking=bool(options.get('enable_thinking') or (options.get('extra_body') or {}).get('enable_thinking') or reasoning)
                ceiling,ip,op_non,op_think,cp=next(t for t in PRICES[model] if inp<=t[0])
                op=op_think if thinking else op_non
                full=(inp*ip+out*op)/1e6
                cache=((inp-cached)*ip+cached*cp+out*op)/1e6
                c={'cohort':cohort,'question_id':int(qid),'call_id':key[0],'attempt':key[1],
                   'message_id':r['id'],'model':model,'node':r.get('node'),'summary_call':key[0] in summary_ids,
                   'input_tokens':inp,'output_tokens':out,'cached_tokens':cached,'reasoning_tokens':reasoning,
                   'thinking':thinking,'input_tier_ceiling':ceiling,'list_cny':full,'cache_adjusted_cny':cache}
                calls.append(c)
                for field in ('input_tokens','output_tokens','cached_tokens','reasoning_tokens'): q[field]+=c[field]
                q['model_list_cny']+=full;q['model_cache_adjusted_cny']+=cache
                if c['summary_call']:q['summary_list_cny']+=full
            own=[s for s in spans.values() if s.get('session_id')==session]
            q['search_ok']=sum(s.get('status')=='ok' for s in own)
            q['search_issued']=sum(s.get('search_tool_calls',0) for s in own)
            q['search_unknown_status']=sum(s.get('status')!='ok' for s in own)
            questions.append(q)
        for f in sorted((run/'逐细则评分/裁判原始记录').rglob('*.json')):
            if '-尝试' in f.name: continue
            d=json.loads(f.read_text())
            judges.append({'cohort':cohort,'source':str(f),**{k:d.get(k) for k in ('task_id','provider','repeat','status','usage','completion_event','stop_reason','response_model','error')},
                           'cost_cny':None,'cost_status':'未核实实际渠道单价及失败流最终用量，不按零元计'})
    returned=[r for r in questions if r['status']!='cancelled_for_switch']
    delivered=[r for r in questions if r['status']=='delivered']
    assert len(returned)==30 and len(delivered)==7 and len(questions)==34
    assert len({r['question_id'] for r in returned})==30
    assert sum(r['search_ok'] for r in questions)==sum(s.get('status')=='ok' for s in search_details)
    groups={'全30题终态':totals(returned),'7份交付报告':totals(delivered),
            '23题失败终态':totals([r for r in returned if r['status']=='failed']),
            '切换中止4次':totals([r for r in questions if r['status']=='cancelled_for_switch']),
            '全部34次实际尝试':totals(questions),
            '旧13题':totals([r for r in returned if r['cohort']=='旧轮']),
            '续跑17题':totals([r for r in returned if r['cohort']=='续跑'])}
    by_model={m:{'calls':sum(c['model']==m for c in calls),
                 **{k:sum(c[k] for c in calls if c['model']==m) for k in ('input_tokens','output_tokens','cached_tokens','reasoning_tokens','list_cny','cache_adjusted_cny')},
                 'max_request_input_tokens':max(c['input_tokens'] for c in calls if c['model']==m)} for m in PRICES}
    dump('公开价格与核算口径.json',{'checked_at':NOW.isoformat(),'currency':'CNY','region':'华北2（北京）',
         'model_price_columns':['input_ceiling','input_per_million','output_non_thinking_per_million','output_thinking_per_million','implicit_cache_per_million'],
         'model_prices':PRICES,'sources':['https://help.aliyun.com/zh/model-studio/qwen-plus','https://help.aliyun.com/zh/model-studio/qwen3-7-plus'],
         'enhanced_search_price_cny':None,'ordinary_mcp_reference_per_call_cny':.029,
         'search_reference_source':'https://help.aliyun.com/zh/model-studio/mcp-introduction',
         'search_boundary':'EnhancedSearch并未确认与普通WebSearch同价，0.029仅条件估算；不默认免费额度或套餐折扣',
         'cli_status':'models info返回TOKEN_EXPIRED；单价改从官方公开网页核对，未读取真实账户账单',
         'excluded':['账户免费额度、活动/套餐折扣','未知usage请求','未确认增强搜索单价','离线GPT/Claude评分渠道费用','验证预检、其他会话、机器与网络等固定成本'],
         'reasoning_tokens':'包含在completion_tokens中，未重复累计','summary_calls':'按call_id与llm_usage对齐，未重复累计'})
    dump('逐请求模型成本.json',calls);dump('逐题费用.json',questions);dump('搜索调用去重记录.json',search_details)
    dump('离线裁判用量与缺口.json',judges);dump('原始用量文件哈希.json',hashes)
    dump('成本汇总.json',{'date':NOW.isoformat(),'timezone':'Asia/Singapore','groups':groups,'by_model':by_model,
         'summary_calls_total':summary_total,'summary_calls_matched':summary_matched,'unmatched_summary_calls':unmatched_summaries,
         'unknown_usage_requests':sum(q['missing_usage_requests'] for q in questions),
         'model_spend_per_delivered_report_including_waste_cny':groups['全部34次实际尝试']['model_cache_adjusted_cny']/7,
         'successful_reports':[{k:r[k] for k in ('question_id','cohort','input_tokens','output_tokens','model_cache_adjusted_cny','search_ok')} for r in delivered]})
    print('OUTPUT='+str(OUT))
    print(json.dumps({'groups':groups,'by_model':by_model,'successful_reports':[{k:r[k] for k in ('question_id','model_cache_adjusted_cny','search_ok')} for r in delivered]},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
