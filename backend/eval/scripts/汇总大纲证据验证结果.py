"""汇总新版独立验证；保留未完成、未评分和语义归因的不确定性。"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def avg(values):
    return round(statistics.mean(values), 3) if values else None


def fmt(value):
    return '未测得' if value is None else str(round(value, 3)) if isinstance(value, float) else str(value)


def critic_score(meta):
    value = meta.get('quality_score')
    if (meta.get('quality_score_basis') == 'report_review_3d_100_v1'
            and meta.get('quality_score_status') != 'not_reviewed'
            and type(value) in (int, float) and 0 <= value <= 100):
        return value
    return None


def safe(text):
    return str(text).replace('|', '／').replace('\n', ' ')


def summarize(output, report):
    records = list(rows(output / '报告与运行结果.jsonl'))
    scores = {str(row['id']): row for row in read(output / '评分汇总.json', [])}
    config = read(output / '运行配置.json', {})
    judge_config = read(output / '裁判配置.json', {})
    session_runs = {r['_meta']['session_id']:r['_meta']['research_run_id'] for r in records}
    trace = defaultdict(lambda: defaultdict(lambda: {'calls':0, 'input':0, 'output':0, 'duration_ms':0}))
    seen = set()
    for event in rows(output / '完整过程埋点.jsonl'):
        if event.get('as_type') != 'generation' or event.get('event') != 'start':
            continue
        ident = event.get('observation_id')
        if ident in seen:
            continue
        seen.add(ident)
        run = event.get('run_id') or session_runs.get(event.get('session_id')); model = event.get('model', 'unknown')
        dest = trace[run][model]; dest['calls'] += 1
        for key in ('input','output'):
            dest[key] += (event.get('usage_details') or {}).get(key, 0) or 0
        dest['duration_ms'] += (event.get('metadata') or {}).get('duration_ms', 0) or 0
    analyses = []
    for record in records:
        ident = str(record['id']); meta = record['_meta']; folder = output / ('题目' + ident)
        checkpoint = read(folder / '最终检查点.json', {})
        state = checkpoint.get('channel_values', {}).get('research', {})
        facts, sources, claims = [state.get(key, []) for key in ('facts','raw_sources','claims')]
        score = scores.get(ident, {})
        completed = bool(record['article'].strip()) and not meta.get('error')
        section_counts = {s['id']:sum(s['id'] in f.get('related_sections',[]) for f in facts) for s in state.get('outline',[])}
        extraction = Counter(m.get('status','unknown') for m in state.get('evidence_extraction_metrics',[]))
        causes = []
        if meta.get('error'):
            causes.append('已测量：运行未交付完整报告；错误：' + meta['error'])
        if any(v == 0 for v in section_counts.values()):
            causes.append('已测量：存在无关联证据章节；需要检查搜索、网页读取或章节关联。')
        if extraction.get('failed') or extraction.get('not_processed'):
            causes.append('已测量：存在失败或未处理的抽取批次；不能把本题材料称为全部抽取完成。')
        invalid = sum(bool(c.get('binding_errors')) or not c.get('evidence_ids') for c in claims)
        if invalid:
            causes.append(f'已测量：{invalid}条 Writer 声明存在证据绑定错误；这不等于已对所有正文论断完成独立核验。')
        verification = state.get('citation_verification') or {}
        if verification.get('status') in {'error', 'incomplete', 'not_executed'}:
            causes.append('已测量：独立引用核验未完成；状态='+str(verification.get('status'))+'，错误类型='+str(verification.get('error_type'))+'。不得当作引用已通过。')
        weaknesses = []
        for provider in ('gpt', 'claude'):
            for repeat in (1,2):
                packet = read(output / '逐细则评分/裁判原始记录' / ('题'+ident) / f'{provider}-第{repeat}次.json', {})
                if packet.get('status') == 'failed':
                    causes.append(f'已测量：{provider}第{repeat}次评分失败：{packet.get("error")}')
                for row in (packet.get('result') or {}).get('scores', []):
                    if row['score'] < 6:
                        weaknesses.append({'provider':provider,'repeat':repeat, **row})
        if weaknesses:
            causes.append('裁判判断：存在低于6/10的细则；具体原因见下方。6分仅为本次分析筛选阈值，不是官方合格线。')
        if not causes:
            causes.append('已测量：未发现运行/绑定层失败；语义质量仍以裁判细则及人工复查为准。')
        item = {'id':record['id'], 'prompt':record['prompt'], 'completed':completed, 'meta':meta,
                'score':score, 'facts':len(facts), 'sources':len(sources), 'claims':len(claims),
                'invalid_claim_bindings':invalid, 'section_evidence_counts':section_counts,
                'extraction_batches':dict(extraction), 'web_reader':state.get('web_reader_stats',{}),
                'runtime_budget':state.get('runtime_budget',{}),
                'checkpoint_bytes':(folder/'最终检查点.json').stat().st_size if checkpoint else None,
                'usage':dict(trace.get(meta['research_run_id'],{})), 'iteration':state.get('iteration'),
                'critic_history':state.get('critic_history',[]),
                'citation_verification':state.get('citation_verification',{}),
                'weak_criteria':sorted(weaknesses,key=lambda r:r['score']), 'analysis':causes}
        analyses.append(item)
    completed = [r for r in analyses if r['completed']]
    scored = [r for r in analyses if r['completed'] and r['score'].get('status') == 'completed']
    partial_scored = [r for r in analyses if not r['completed'] and r['score'].get('status') == 'completed']
    total = len(config.get('question_ids', [])) or 30
    summary = {'date':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(), 'commit':config.get('git_commit'),
        'working_tree_dirty':config.get('git_dirty'), 'expected':total,
        'started':len(list(output.glob('题目*/运行身份.json'))),
        'attempted':len(records), 'reports_completed':len(completed), 'fully_scored':len(scored),
        'partial_reports_scored':len(partial_scored), 'partial_ensemble_mean':avg([r['score']['ensemble']['total'] for r in partial_scored]),
        'report_completion_rate':len(completed)/total,
        'ensemble_mean':avg([r['score']['ensemble']['total'] for r in scored]),
        'judges':{p:avg([r['score']['judges'][p]['total'] for r in completed if p in r['score'].get('judges',{})]) for p in ('gpt','claude')},
        'online_critic_mean':avg([critic_score(r['meta']) for r in completed if critic_score(r['meta']) is not None]),
        'elapsed_mean_s':avg([r['meta']['duration_s'] for r in analyses]), 'questions':analyses}
    (output/'效果指标与逐题分析.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    rel = output.relative_to(ROOT)
    lines = ['# 大纲证据中文30题验证结果及逐题分析', '',
        f'评估记录时间：{summary["date"]}。代码提交：`{summary["commit"]}`。仅评估新版，不比较旧方案。', '',
        f'工作区包含未提交修改：`{summary["working_tree_dirty"]}`；准确运行代码以原始目录内的源码快照与哈希为准。', '',
        '## 数据与评分口径', '',
        f'数据集：`{config.get("dataset")}`；题目文件 SHA256：`{config.get("dataset_sha256")}`。固定{total}道中文题；独立评估集未用于调参。',
        f'原始目录：`{rel}`。包含报告与运行结果、逐题原始SSE/事件、数据库导出、最终检查点、代码快照、裁判请求及返回。',
        f'离线主指标复用逐细则双裁判：GPT `{judge_config.get("gpt",{}).get("model")}`、Claude `{judge_config.get("claude",{}).get("model")}`，各两次，先平均同裁判两次，再等权平均两裁判。细则及维度按原权重归一化，量尺0–10。',
        '在线 Critic 的可读性、全面性、深度采用运行时分数，独立报告；不与离线0–10分混为一个指标。中断运行中已存在的完整草稿另做诊断评分，不并入成功交付报告的主均分；没有报告或未完成评分不虚构零分。', '',
        '## 核心指标', '', '| 指标 | 结果 |', '|---|---|',
        f'| 已启动题数 | {summary["started"]}/{total} |', f'| 已返回运行结果题数 | {len(records)}/{total} |', f'| 完整报告 | {len(completed)}/{total}（{len(completed)/total:.1%}） |',
        f'| 成功交付报告完成双裁判评分 | {len(scored)}/{total} |', f'| 中断草稿单独完成双裁判评分 | {len(partial_scored)} |', f'| 中断草稿诊断均分（不并入主分数） | {fmt(summary["partial_ensemble_mean"])} / 10 |', f'| 双裁判平均总分 | {fmt(summary["ensemble_mean"])} / 10 |',
        f'| GPT平均总分 | {fmt(summary["judges"]["gpt"])} / 10 |', f'| Claude平均总分 | {fmt(summary["judges"]["claude"])} / 10 |',
        f'| 在线Critic平均总分 | {fmt(summary["online_critic_mean"])} |', f'| 逐题平均耗时 | {fmt(summary["elapsed_mean_s"])}秒 |', '',
        '## 逐题指标', '', '| 题号 | 完整报告 | 双裁判总分 | 在线Critic | 来源/证据 | 耗时秒 |', '|---|---|---|---|---|---|']
    for row in analyses:
        value = critic_score(row['meta'])
        critic_display = fmt(value) if value is not None else '尚未评审或无有效评分'
        lines.append(f'| {row["id"]} | {"是" if row["completed"] else "否"} | {fmt((row["score"].get("ensemble") or {}).get("total"))} | {critic_display} | {row["sources"]}/{row["facts"]} | {row["meta"]["duration_s"]} |')
    lines += ['', '## 模型用量', '', '下表是本轮本地轨迹中模型返回的 token，用于追溯应用调用；不等于供应商账单。没有可靠价格或账单核对，不估造金额。', '', '| 模型 | 调用数 | 输入token | 输出token |', '|---|---|---|---|']
    totals = defaultdict(Counter)
    for models in trace.values():
        for model, usage in models.items():totals[model].update(usage)
    for model, usage in totals.items():lines.append(f'| {model} | {usage["calls"]} | {usage["input"]} | {usage["output"]} |')
    lines += ['', '## 逐题问题与归因边界', '']
    for row in analyses:
        lines += [f'### 题目{row["id"]}', '', row['prompt'], '',
            f'原始材料：`{rel}/题目{row["id"]}/`。章节证据数：`{json.dumps(row["section_evidence_counts"],ensure_ascii=False)}`；抽取批次：`{json.dumps(row["extraction_batches"],ensure_ascii=False)}`。',
            f'在线Critic三维：`{json.dumps(row["meta"].get("quality_dimension_scores"),ensure_ascii=False)}`；完成原因：`{row["meta"].get("completion_reason")}`。', '']
        lines += ['- '+safe(cause) for cause in row['analysis']]
        for weak in row['weak_criteria'][:4]:
            reason=weak.get('reason') or weak.get('rationale') or weak.get('explanation') or ''
            lines.append(f'- {weak["provider"]}第{weak["repeat"]}次，细则 `{weak["criterion_id"]}`：{weak["score"]}/10。{safe(reason)}')
        lines += ['']
    lines += ['## 局限、结论与下一步', '',
        '已测量：本轮完成率、评分结果、实际请求用量、检查点内证据关联及程序校验错误。裁判给分是模型判断，并非事实真值。',
        '间接推断：来源少、抽取失败或无章节证据可能解释报告覆盖不足；仅凭这些统计不能证明责任一定在搜索、读取、抽取或Writer。应结合对应原始网页、模型输入输出与报告逐项核对。',
        '尚未评估：独立评估集泛化效果、所有网页事实的人工召回率、供应商账单金额。构造长网页机制测试不能代替真实模型长文召回测试。',
        '下一步：先处理本报告列出的运行失败和证据绑定问题，再根据两位裁判共同指出的低分细则核对实际来源与抽取结果；如修改代码，应创建新的运行目录和结果报告，保留本轮记录。', '']
    report.write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k!='questions'},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();summarize(args.output.resolve(),args.report.resolve())
