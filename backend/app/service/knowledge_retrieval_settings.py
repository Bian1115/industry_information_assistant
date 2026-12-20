"""普通知识库检索参数，不参与研究网页证据处理。"""
import os
from pydantic import BaseModel, Field, model_validator

class KnowledgeRetrievalSettings(BaseModel):
    context_tokens: int = Field(default=8192, ge=128)
    context_top_k: int = Field(default=8, ge=1, le=60)
    coarse_page_size: int = Field(default=128, ge=1, le=512)
    coarse_pages: int = Field(default=3, ge=1, le=16)
    rrf_k: int = Field(default=60, ge=1)
    rerank_model: str = "qwen3-rerank"
    rerank_max_input_tokens: int = Field(default=4000, ge=64, le=4000)
    rerank_max_request_tokens: int = Field(default=110000, ge=128, le=120000)
    rerank_max_documents: int = Field(default=500, ge=1, le=500)

    @model_validator(mode="after")
    def validate_retrieval(self):
        if self.context_top_k > self.coarse_page_size * self.coarse_pages:
            raise ValueError("精排TopK不能超过粗排分页候选上限")
        return self

    @classmethod
    def from_env(cls):
        values = {}
        for name, field in cls.model_fields.items():
            raw = os.getenv("KNOWLEDGE_RETRIEVAL_" + name.upper())
            if raw is not None:
                if field.annotation is bool:
                    if raw not in {"0", "1", "true", "false"}:
                        raise ValueError("KNOWLEDGE_RETRIEVAL_ENABLED需要布尔值")
                    values[name] = raw in {"1", "true"}
                elif field.annotation is int:
                    values[name] = int(raw)
                else:
                    values[name] = raw
        result = cls(**values)
        return result
