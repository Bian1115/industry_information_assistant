from pathlib import Path
import json,hashlib
OUT=Path(__file__).resolve().parent
def save(n,groups,strengths,weaknesses,risks,comment,prefix='历史'):
 t=next(t for t in json.loads((OUT/'历史成功报告评分输入.json').read_text()) if t['id']==n);rows=[]
 for d,items in groups.items():
  cs=[c for c in t['criteria'] if c['dimension']==d];assert len(cs)==len(items),(n,d,len(cs),len(items))
  for c,(score,reason,quote) in zip(cs,items):
   assert not quote or quote in t['article'],(n,quote)
   rows.append(dict(criterion_id=c['criterion_id'],score=score,reason=reason,evidence_quote=quote))
 assert len(rows)==len(t['criteria'])
 dims={d:sum(r['score']*c['weight'] for r,c in [(next(r for r in rows if r['criterion_id']==c['criterion_id']),c) for c in t['criteria'] if c['dimension']==d])/sum(c['weight'] for c in t['criteria'] if c['dimension']==d) for d in groups}
 result={'题号':n,'评分者':'当前聊天助手独立逐条评阅，非人类金标、非双裁判','来源运行':t['来源运行'],'report_sha256':t['report_sha256'],'评分日期':'2026-11-21','scores':rows,'dimensions':dims,'dimension_weight':t['dimension_weight'],'weighted_total':sum(dims[d]*w for d,w in t['dimension_weight'].items()),'strengths':strengths,'weaknesses':weaknesses,'fact_risks':risks,'overall_comment':comment,'边界':'按完整正文与官方逐题细则评分；不联网核实事实，未核实疑点不判定为事实错误。'}
 (OUT/f'{prefix}题{n}-助手评分.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(n,result['weighted_total'])
