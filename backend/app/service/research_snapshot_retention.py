"""研究原文档案随所属会话删除；不使用下载缓存TTL。"""
import shutil
from service.deep_research_v2.outline_evidence import snapshot_root, safe_component


def remove_session_snapshots(user_id, session_id):
    path=snapshot_root()/safe_component(user_id)/safe_component(session_id)
    shutil.rmtree(path, ignore_errors=True)
