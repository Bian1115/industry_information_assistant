"""为研究智能体的 GPT 请求创建使用独立配置的客户端。"""
import os
import httpx
from service.llm_client import create_async_openai_client, default_timeout


def create_gpt_client():
    key = os.getenv("RESEARCH_GPT_API_KEY", "")
    if not key:
        raise ValueError("搜索/写作 GPT 缺少 RESEARCH_GPT_API_KEY")
    proxy = os.getenv("RESEARCH_GPT_PROXY") or None
    return create_async_openai_client(api_key=key,
        base_url=os.getenv("RESEARCH_GPT_BASE_URL", "https://api.openai.com/v1"), max_retries=0,
        http_client=httpx.AsyncClient(proxy=proxy, trust_env=False, timeout=default_timeout()))
