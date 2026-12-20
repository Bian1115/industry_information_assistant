"""报告逐题落盘后启动独立评分；每份报告每个裁判重复两次，失败不无限重试。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import hashlib
from pathlib import Path
import sys
import time

BACKEND = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BACKEND), str(BACKEND / 'app')]
from eval import 报告双裁判 as judge


def main(output, dataset):
    config, common = judge.configuration(), judge.common_prompt()
    judge.save_json(output / '裁判配置.json', config)
    (output / '裁判提示词.txt').write_text(common)
    scheduled, futures, packets = set(), {}, {}
    tasks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            reports = output / '报告与运行结果.jsonl'
            if reports.exists():
                try:
                    tasks = judge.load_tasks(dataset, reports)
                except json.JSONDecodeError:
                    # 采集器正在追加最后一行，下一次读取完整文件。
                    time.sleep(1)
                    continue
                drafts=[]
                for task in tasks:
                    if task['generation_status'] == 'completed':
                        continue
                    checkpoint=output/f"题目{task['id']}"/'最终检查点.json'
                    if not checkpoint.exists():
                        continue
                    state=json.loads(checkpoint.read_text()).get('channel_values',{}).get('research',{})
                    article=state.get('final_report') or ''
                    if not article.strip():
                        continue
                    task.update(article=article, report_sha256=hashlib.sha256(article.encode()).hexdigest(),
                                generation_status='partial_report', report_origin='中断运行最终检查点中的既有草稿')
                    (checkpoint.parent/'中断草稿.md').write_text(article)
                    drafts.append({'id':task['id'],'report_sha256':task['report_sha256'],'source':str(checkpoint)})
                judge.save_json(output/'中断草稿评分清单.json',drafts)
                for task in tasks:
                    ident = str(task['id'])
                    if task['generation_status'] not in {'completed','partial_report'} or ident in scheduled:
                        continue
                    scheduled.add(ident)
                    print('开始评分', ident, task['generation_status'], flush=True)
                    for provider in judge.PROVIDERS:
                        for repeat in (1, 2):
                            future = pool.submit(judge.grade_once, task, provider, repeat, common,
                                                 config, output / '逐细则评分')
                            futures[future] = ident
            for future, ident in list(futures.items()):
                if future.done():
                    packet = future.result()
                    packets.setdefault(ident, []).append(packet)
                    del futures[future]
                    print('裁判返回', ident, packet['provider'], packet['repeat'], packet['status'], flush=True)
            if tasks:
                results = [judge.aggregate(task, packets.get(str(task['id']), [])) for task in tasks]
                judge.save_json(output / '评分汇总.json', results)
                judge.save_json(output / '裁判冻结输入.json', tasks)
                judge.save_json(output / '评分进度.json', {
                    'updated_at': datetime.now().isoformat(), 'scheduled': len(scheduled),
                    'completed': sum(r['status'] == 'completed' for r in results),
                    'pending_calls': len(futures)})
            if (output / '采集完成.json').exists() and not futures:
                judge.save_json(output / '评分完成.json', {'date': datetime.now().isoformat(),
                    'reports_scheduled': len(scheduled), 'fully_scored': sum(r['status'] == 'completed' for r in results)})
                break
            time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=Path('/Users/bxy/Desktop/DeepResearch验证集'))
    args = parser.parse_args()
    main(args.output.resolve(), args.dataset)
