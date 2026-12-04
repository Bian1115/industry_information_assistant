"""研究 Agent 的 OpenAI Responses 请求与用量转换，不回放服务端会话。"""
import os
from types import SimpleNamespace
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


def request_payload(kwargs, agent_name):
    role = "SCOUT" if agent_name == "DeepScout" else "WRITER"
    payload = {"model": kwargs["model"], "input": kwargs["messages"], "store": False,
               "max_output_tokens": kwargs["max_tokens"],
               "reasoning": {"effort": os.getenv(f"RESEARCH_GPT_REASONING_{role}", "low" if role == "SCOUT" else "medium")}}
    if kwargs.get("response_format"):
        payload["text"] = {"format": {"type": "json_object"}}
    return payload


async def complete(client, payload):
    result = await client.responses.create(**payload)
    if result.status != "completed":
        raise ValueError("GPT响应未完整完成：" + str(result.status))
    if any(getattr(p, "type", "") == "refusal" for i in result.output
           for p in getattr(i, "content", [])):
        raise ValueError("GPT拒绝生成")
    if not result.output_text:
        raise ValueError("GPT未返回正文")
    raw = result.usage
    # 保持项目预算账本及追踪字段的含义：输出用量包含推理token。
    usage = SimpleNamespace(prompt_tokens=raw.input_tokens, completion_tokens=raw.output_tokens,
                            total_tokens=raw.total_tokens) if raw else None
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result.output_text),
                                                   finish_reason="stop")], usage=usage)
