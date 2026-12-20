"""根据助手逐条审阅标注汇总；分数不是独立人工金标。"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'backend/eval/data/豆包与阿里搜索配对实测-20261120-205853'
# 每行严格对应该查询服务返回的前5条。2=直接匹配，1=部分匹配，0=无关。
LABELS = {
 (1,'aliyun'): ([1,1,1,1,1], ['统计公报百科，未证明最终核实','同公报的另一个百科URL','经济概况，未证明最终核实','明确为初步核算','公报转载明确为初步核算']),
 (1,'doubao'): ([1,1,1,1,1], ['统计局原始解读，但为初步核算','公报报道为初步核算','全年GDP报道为初步核算','公报报道为初步核算','新华社报道初步数据，非最终核实']),
 (2,'aliyun'): ([2,2,2,2,2], ['地方政府转载对应公报','科技统计站转载对应公报','百科概述对应公报','发改委转载对应公报','科技厅转载对应公报']),
 (2,'doubao'): ([2,2,2,2,2], ['统计局英文版对应公报','央广转载公报数据报道','头条报道对应公报数据','头条报道对应公报数据','京报转载对应公报数据']),
 (3,'aliyun'): ([2,2,2,2,2], ['百科直接介绍对应政策','百科对应国发2025年11号','夸克百科介绍对应政策','百度百科介绍对应政策','国务院公报正式原文']),
 (3,'doubao'): ([2,1,2,2,2], ['政府网发布该意见消息','政策文件目录，非单篇文件','央视报道该意见','地方政府转载正式意见','国务院会议审议该意见的直接解读']),
 (4,'aliyun'): ([2,2,2,2,2], ['政府网正式办法','网信办转载正式办法','公安厅转载正式办法','百科包含正式条文','飞书转载正式条文，非官方来源']),
 (4,'doubao'): ([2,2,1,2,1], ['第三方正式条文转载','政府网正式办法繁体版','仅摘编部分条文，未提供完整原文','地方政府转载正式办法','政策资讯及合规提示，非办法原文']),
 (5,'aliyun'): ([2,2,2,2,2], ['新华社全年产销报道的搜狐转载','新华社全年产销报道的中国日报转载','新华社全年产销报道的四川政府转载','新华社全年产销报道的湖北政府转载','新华社全年产销报道的央广转载']),
 (5,'doubao'): ([2,2,2,2,2], ['中汽协全年发布，含新能源产销数据','同中汽协发布的另一URL，内容重复','中国质量网全年数据报道','央视全年数据报道','中国质量报全年数据报道']),
 (6,'aliyun'): ([2,2,2,2,2], ['年报研发费用报道','公司官网2024年年报PDF及研发费用表','投资社区表格含2024费用，可靠性未核验','年报研发费用报道转载','2024年报材料及费用表摘录']),
 (6,'doubao'): ([2,2,2,2,2], ['证券报年报研发投入报道','年报研发投入报道转载','省经济信息中心转载，含研发费用','证券报报道转载，含研发投入','中国日报年报解读，含研发投入']),
 (7,'aliyun'): ([2,2,2,2,2], ['FLANN非线性传感器校正研究','知网学位论文神经网络非线性校正','神经网络非线性传感器校正文档','同主题研究文档转载','神经网络校正方法论文摘要']),
 (7,'doubao'): ([2,2,2,2,2], ['PubMed传感器非线性神经网络论文','PMC温度传感器校准与LSTM论文','出版商非线性校正论文，与第1条同研究','IEEE传感器系统误差神经网络校正','出版商校准论文，与第2条同研究']),
 (8,'aliyun'): ([1,2,2,2,2], ['膜污染机理综述，仅一般讨论AI预测前景','期刊机器学习膜处理综述','知网AI膜污染预测综述','知网深度学习膜污染诊断预测学位论文','AI预测水处理膜污染综述报道']),
 (8,'doubao'): ([2,2,2,2,2], ['膜污染小样本预测研究报道','官方专利机器学习膜污染预测预警','研发参与方介绍MBR-Net研究','学术平台GRU纳滤膜污染预测论文','学术数据库AI膜污染预测论文']),
 (9,'aliyun'): ([2,2,2,2,2], ['同名论文解读','原始RAG论文内容总结','同名论文精读','同名论文分享','同名论文速读']),
 (9,'doubao'): ([1,2,1,2,2], ['另一篇RAG证据选择论文，不是目标原始论文','ACM目标论文书目及摘要','另一篇RAG问答研究，不是目标原始论文','目标论文的官方评审意见，直接介绍该论文','NeurIPS目标论文PDF']),
 (10,'aliyun'): ([2,2,2,2,2], ['同名论文精读','同名论文解读','同名论文位置效应介绍','与第2条相同文章的桌面URL','同名论文精读']),
 (10,'doubao'): ([1,2,2,2,1], ['TACL全年目录，包含目标论文但不是单篇','目标论文arXiv页面','目标论文知识库解读提交','目标论文ACL PDF','Found in the Middle后续论文，不是目标论文']),
 (11,'aliyun'): ([2,1,1,2,2], ['报告介绍2024年50名医生诊断试验','92名医生管理推理试验，不是目标诊断试验','同一管理推理试验，主题相近但条件不符','周报直接介绍目标50人诊断试验','目标诊断试验评论的中文转载']),
 (11,'doubao'): ([2,1,2,2,1], ['JAMA目标诊断试验评论','另一项GPT-4o诊断试验，模型与年份不符','PubMed目标50名医生诊断研究摘要','JAMA目标随机诊断试验','2025管理推理试验，非目标诊断试验']),
 (12,'aliyun'): ([2,2,2,2,1], ['直接介绍WHO 2024多模态指南','直接介绍该指南及文件链接','该指南中文翻译论文书目摘要','WHO发布该指南的中文官方消息','参考文献汇编中含指南摘要，非专门指南页面']),
 (12,'doubao'): ([1,2,2,2,1], ['WHO泛AI治理演讲，未专门说明该指南','WHO发布该指南的西班牙文官方消息','联合国新闻直接介绍该指南','指南参与作者机构的正式成果书目','WHO新闻目录包含目标标题，非专门页面']),
}

def main():
    rows = [json.loads(x) for x in (OUT/'逐次原始结果.jsonl').read_text().splitlines()]
    assert len(rows)==24 and len(LABELS)==24
    labels=[]
    for row in rows:
        grades,reasons=LABELS[row['id'],row['provider']]
        assert len(row['results'])>=5 and len(grades)==len(reasons)==5
        for rank,(result,grade,reason) in enumerate(zip(row['results'][:5],grades,reasons),1):
            labels.append({'query_id':row['id'],'provider':row['provider'],'rank':rank,
                'title':result['title'],'url':result['url'],'grade':grade,'reason':reason})
    (OUT/'前五条逐条相关性标注.json').write_text(json.dumps({'reviewer':'当前助手，非盲审、非独立人工金标',
        'scope':'标题、URL与返回摘要；长摘要先读片段，有疑义再读更多；未逐页核验原文',
        'labels':labels},ensure_ascii=False,indent=2))
    metrics={}
    for provider in ['doubao','aliyun']:
        part=[r for r in rows if r['provider']==provider]
        ann=[x for x in labels if x['provider']==provider]
        times=[r['duration_ms'] for r in part]
        metrics[provider]={'calls':len(part),'successes':sum(r['status']=='ok' for r in part),
            'returned_results':sum(len(r['results']) for r in part),'reviewed':len(ann),
            'direct_matches':sum(x['grade']==2 for x in ann),'partial_matches':sum(x['grade']==1 for x in ann),
            'p_at_5_direct':sum(x['grade']==2 for x in ann)/len(ann),
            'mean_grade':statistics.mean(x['grade'] for x in ann),
            'mean_ms':round(statistics.mean(times),2),'median_ms':round(statistics.median(times),2),
            'min_ms':min(times),'max_ms':max(times),'actual_cost':None,
            'p_at_5_excluding_query1':sum(x['grade']==2 for x in ann if x['query_id']!=1)/55}
    comparisons=[]
    for i in range(1,13):
        record={'id':i}
        for provider in ['doubao','aliyun']:
            ann=[x for x in labels if x['provider']==provider and x['query_id']==i]
            record[provider]=sum(x['grade']==2 for x in ann)
        record['winner']='tie' if record['doubao']==record['aliyun'] else ('doubao' if record['doubao']>record['aliyun'] else 'aliyun')
        comparisons.append(record)
    summary={'metrics':metrics,'paired_comparison':comparisons,
             'new_search_tool_calls':24,'independent_queries':12,'actual_cost_verified':False}
    (OUT/'评估指标汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
