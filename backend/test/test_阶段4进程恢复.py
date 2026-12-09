"""真实进程、真实 PostgreSQL 的恢复验收；无数据库时跳过，绝不以SQLite替代。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import time
from uuid import uuid4
import pytest
from test_空库基线迁移 import create_migrated_database

@pytest.fixture
def process_database():
    # 每个参数化用例独立迁移数据库；上一用例即使异常也不能抢走下一用例的任务。
    yield from create_migrated_database()


def run_process_group(command, *, timeout, **kwargs):
    process=subprocess.Popen(command,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,**kwargs)
    try:
        stdout,stderr=process.communicate(timeout=timeout)
        return subprocess.CompletedProcess(command,process.returncode,stdout,stderr)
    finally:
        # 无论成功、断言失败或超时，都杀整个独立进程组，包括暂停中的执行器。
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.communicate(timeout=5)


SCRIPT=Path(__file__).resolve().parents[1]/'app/scripts/阶段4后台执行器验收.py'


def test_acceptance_refuses_main_database_before_importing_app(tmp_path):
    result=subprocess.run([sys.executable,str(SCRIPT),'汇总','--数据库','postgresql://localhost/industry_assistant',
                           '--输出',str(tmp_path/'结果')],capture_output=True,text=True)
    assert result.returncode!=0 and '禁止主库' in result.stderr
    assert not (tmp_path/'结果').exists()


@pytest.mark.parametrize('scenario,extra',[
    ('并发',['--进程数','2','--研究数','2','--聊天数','3']),
    ('并发',['--进程数','1','--研究数','3','--聊天数','1']),
    ('并发',['--进程数','1','--研究数','0','--聊天数','7']),
    ('崩溃恢复',['--任务类型','research']),
    ('崩溃恢复',['--任务类型','chat']),
    ('崩溃恢复',['--中断点','首检查点前']),
    ('崩溃恢复',['--中断点','待合并结果']),
    ('崩溃恢复',['--中断点','终态未交付']),
    ('暂停接管',['--任务类型','research']),
    ('暂停接管',['--任务类型','chat']),
    ('取消验收',['--任务类型','chat']),
    ('取消验收',['--任务类型','research']),
])
def test_real_process_acceptance(process_database,tmp_path,scenario,extra):
    engine,_=process_database
    env=os.environ.copy();env['STAGE4_DATABASE_URL']=engine.url.set(drivername='postgresql').render_as_string(hide_password=False)
    output_root=Path(os.getenv('STAGE4_ACCEPTANCE_OUTPUT_DIR',str(SCRIPT.parents[2]/'eval/data/数据库重建阶段4-Codex实施-20261208')))
    output=output_root/('进程验收-'+scenario+'-'+uuid4().hex[:8])
    result=run_process_group([sys.executable,str(SCRIPT),scenario,'--输出',str(output),*extra],
        env=env,timeout=300)
    report=json.loads((output/'验收结果.json').read_text())
    assert result.returncode==0, (report,result.stderr[-2000:])
    assert report['状态']=='passed'
    tasks=report['详情']['任务']
    assert tasks and all(t['status']==('cancelled' if scenario=='取消验收' else 'completed') for t in tasks.values())
    assert all(t['attempt']==(1 if scenario in {'并发','取消验收'} else 2) for t in tasks.values())


@pytest.mark.parametrize('timeout_parent',[False,True])
def test_process_group_cleanup_includes_descendants(tmp_path,timeout_parent):
    import select
    pid_file=tmp_path/'子进程编号.txt'
    read_fd,write_fd=os.pipe()
    code="import subprocess,sys,time; from pathlib import Path; fd=int(sys.argv[3]); p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],pass_fds=(fd,),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60 if sys.argv[2]=='yes' else 0)"
    command=[sys.executable,'-c',code,str(pid_file),'yes' if timeout_parent else 'no',str(write_fd)]
    try:
        if timeout_parent:
            with pytest.raises(subprocess.TimeoutExpired):run_process_group(command,timeout=.5,pass_fds=(write_fd,))
        else:
            assert run_process_group(command,timeout=3,pass_fds=(write_fd,)).returncode==0
        assert int(pid_file.read_text())>0
    finally:os.close(write_fd)
    try:
        # 孙进程继承写端且不主动关闭；EOF 证明整组清理已关闭它持有的句柄。
        assert select.select([read_fd],[],[],2)[0], '执行器子进程仍持有管道'
        assert os.read(read_fd,1)==b''
    finally:os.close(read_fd)


def test_acceptance_output_directory_environment(monkeypatch,tmp_path):
    import runpy
    monkeypatch.setenv('STAGE4_ACCEPTANCE_OUTPUT_DIR',str(tmp_path/'隔离结果'))
    module=runpy.run_path(str(SCRIPT))
    assert module['parser']().parse_args(['汇总']).输出==tmp_path/'隔离结果'
