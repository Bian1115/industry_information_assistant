"""研究原文档案随所属会话删除；不使用下载缓存TTL。"""
import shutil
from service.deep_research_v2.outline_evidence import snapshot_root, safe_component


def remove_session_snapshots(user_id, session_id):
    path=snapshot_root()/safe_component(user_id)/safe_component(session_id)
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        # 仅目标会话目录已不存在才成功；目录内部的 I/O 错误仍向调用方抛出。
        if path.exists():
            raise
