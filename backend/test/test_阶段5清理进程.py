"""待Claude本机验收：真实进程清单互斥、三处强杀恢复和旧执行者数据库拒写。"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from service import session_retention_service as retention
from test_阶段4进程恢复 import run_process_group
from 阶段5测试数据 import stage5, seed_case

SCRIPT = Path(__file__).with_name('阶段5进程工作器.py')


def run_case(case, uid, sid, point):
    (case.output / 'Redis替身键.json').write_text(json.dumps(sorted(case.memory.redis.values), ensure_ascii=False))
    env = os.environ.copy()
    env.update(STAGE5_DATABASE_URL=case.url, EVAL_TRACE_ENABLED='1', LANGFUSE_ENABLED='0')
    env.pop('EVAL_TRACE_LOCAL_FILE', None)
    result = run_process_group([sys.executable, str(SCRIPT), '编排', '--sid', str(sid), '--uid', str(uid),
        '--output', str(case.output), '--point', point], env=env, timeout=90)
    (case.output / '进程标准输出.txt').write_text(result.stdout)
    (case.output / '进程错误输出.txt').write_text(result.stderr)
    assert result.returncode == 0, result.stderr[-6000:]
    report = json.loads((case.output / '进程验收结果.json').read_text())
    assert report['状态'] == 'passed'
    keys = json.loads((case.output / 'Redis替身键.json').read_text())
    assert keys == []
    # 父进程观察器从共享替身文件读取子进程真正执行DEL后的状态。
    case.memory.redis.values = {key: '{}' for key in keys}


def test_进程入口拒绝主库且不建产物(tmp_path):
    output = tmp_path / '禁止生成'
    env = os.environ.copy(); env['STAGE5_DATABASE_URL'] = 'postgresql://localhost/industry_assistant'
    result = subprocess.run([sys.executable, str(SCRIPT), '消费', '--sid','无效','--uid','无效',
        '--output',str(output)], capture_output=True, text=True, env=env, timeout=10)
    assert result.returncode != 0 and '禁止主库' in result.stderr and not output.exists()


def test_两进程领同清单目录Redis并发峰值为一(stage5, monkeypatch):
    uid, sid, tids = seed_case(stage5, expired=False)
    monkeypatch.setattr(retention, '_try_own_purge', lambda *a: None)
    retention.delete_session_with_purge(sid, uid)
    run_case(stage5, uid, sid, '并发')


@pytest.mark.parametrize('point', ['A提交后','检查点SQL后','删目录后'])
def test_强杀后重启恢复并完成(stage5, point):
    uid, sid, tids = seed_case(stage5, expired=False)
    run_case(stage5, uid, sid, point)


def test_旧执行者恢复后拒绝全部任务持久化(stage5):
    uid, sid, tids = seed_case(stage5, expired=False, rich=False, status='queued')
    run_case(stage5, uid, sid, '旧执行者')
