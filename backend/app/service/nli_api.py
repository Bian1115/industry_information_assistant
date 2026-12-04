"""核验客户端的供应商配置；独立 DeepSeek 密钥不发送给研究主模型服务。"""
from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class NLIAPIConfig:
    provider: str
    base_url: str
    api_key: str = field(repr=False)
    extra_body: dict


def resolve_nli_api(model_id: str) -> NLIAPIConfig:
    if model_id == "deepseek-v4-pro":
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ValueError("DeepSeek 核验缺少 DEEPSEEK_API_KEY")
        return NLIAPIConfig(
            provider="deepseek",
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip().rstrip("/"),
            api_key=key,
            extra_body={"thinking": {"type": "disabled"}},
        )
    if model_id == "qwen3-max":
        from config.llm_config import LLMConfig
        config = LLMConfig()
        if not config.api_key:
            raise ValueError("Qwen 核验缺少 DASHSCOPE_API_KEY")
        return NLIAPIConfig("dashscope", config.base_url, config.api_key, {"enable_thinking": False})
    raise ValueError("不支持的 API 核验模型：" + model_id)
