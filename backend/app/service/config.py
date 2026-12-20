# Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
# 未经授权，禁止转售或仿制。

import os
from typing import Dict, Any

class ServiceConfig:
    """Configuration for service API connections"""

    @staticmethod
    def get_api_config() -> Dict[str, Any]:
        """
        Get API configuration from environment variables or default settings

        Returns:
            Dictionary with API configuration
        """
        return {
            'base_url': os.environ.get('API_BASE_URL', 'http://localhost:9380'),
            'api_key': os.environ.get('API_KEY', 'ragflow-FiZjAzYTVjMWM1YTExZjA4MGFmNTZlOT'),
            'default_dataset_id': os.environ.get('DEFAULT_DATASET_ID', '5299f1501c5a11f0a5ea56e92569c6d7'),
            'serper_api_key': os.environ.get('SERPER_API_KEY', '485a749de588ba9426d5de22f4ca1614a70e2e28'),
            'milvus_host': os.environ.get('MILVUS_HOST', 'localhost'),
            'milvus_port': int(os.environ.get('MILVUS_PORT', '19530')),
            'policy_collection': os.environ.get('POLICY_COLLECTION', 'policy_documents'),
            # DeepResearch API keys
            'bochaai_api_key': os.environ.get('BOCHA_API_KEY', ''),
            'dashscope_api_key': os.environ.get('DASHSCOPE_API_KEY', ''),
            'dashscope_base_url': os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
        }

    @staticmethod
    def get_task_config():
        values = {}
        for name, default in (("TASK_MAX_CONCURRENT_RESEARCH", 2),
                              ("TASK_MAX_CONCURRENT_CHAT", 5), ("TASK_MAX_INTERRUPTIONS", 3)):
            raw = os.getenv(name, str(default))
            if not raw.isdecimal() or int(raw) < 1:
                raise ValueError(f"{name} 必须是正整数")
            values[name] = int(raw)
        return values

    @staticmethod
    def get_task_stream_config():
        """订阅轮询间隔、每批事件数、心跳间隔；验收时可调小间隔。"""
        values = {}
        for name, default, cast in (("TASK_STREAM_POLL_SECONDS", "0.5", float),
                                    ("TASK_STREAM_BATCH_SIZE", "500", int),
                                    ("TASK_STREAM_HEARTBEAT_SECONDS", "15", float)):
            raw = os.getenv(name, default)
            try:
                value = cast(raw)
            except ValueError as exc:
                raise ValueError(f"{name} 必须是正数") from exc
            if not value > 0 or (cast is int and value > 2000):
                raise ValueError(f"{name} 超出允许范围")
            values[name] = value
        return values

    @staticmethod
    def get_research_delta_config():
        """每个研究显示对象的刷新间隔（毫秒）和字符数。"""
        values = {}
        for name, default in (("RESEARCH_DELTA_FLUSH_MS", "300"),
                              ("RESEARCH_DELTA_FLUSH_CHARS", "400")):
            raw = os.getenv(name, default)
            if not raw.isdecimal() or int(raw) < 1:
                raise ValueError(f"{name} 必须是正整数")
            values[name] = int(raw)
        return values
