"""只读导出本轮运行的预算规则、阶段尝试及实际模型请求用量。"""
import argparse
from pathlib import Path
import sys
import json

BACKEND = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BACKEND / 'app'), str(BACKEND)]
from dotenv import load_dotenv
load_dotenv(BACKEND / '.env')
from core.database import SessionLocal
from models.research_budget import ResearchBudget, ResearchBudgetAttempt, ResearchBudgetCall
from eval.scripts.采集通用研究评测集 import save


def export(output):
    records = [json.loads(line) for line in (output/'报告与运行结果.jsonl').read_text().splitlines()]
    with SessionLocal() as db:
        for row in records:
            run = row['_meta']['research_run_id']
            headers = db.query(ResearchBudget).filter_by(run_id=run).all()
            attempts = db.query(ResearchBudgetAttempt).filter_by(run_id=run).all()
            calls = db.query(ResearchBudgetCall).join(ResearchBudgetAttempt).filter(ResearchBudgetAttempt.run_id==run).all()
            result = {name:[{column.name:getattr(item,column.name) for column in item.__table__.columns} for item in items]
                      for name,items in [('预算规则',headers),('阶段尝试',attempts),('模型调用',calls)]}
            save(output/f'题目{row["id"]}'/'预算与模型累计用量.json',result)
    print('已导出预算账本',len(records),'题')


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();export(args.output)
