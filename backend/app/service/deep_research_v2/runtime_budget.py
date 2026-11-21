"""DeepResearch 预算配置。总时长或阶段秒数为 0 时关闭对应限时，仍记录消耗。"""

from __future__ import annotations

import os
from typing import Dict


DEFAULT_PHASE_SECONDS: Dict[str, int] = {
    "ChiefArchitect": 0,
    "DeepScout": 0,
    "DataAnalyst": 0,
    "CodeWizard": 0,
    "LeadWriter": 0,
    "CriticMaster": 0,
}


def _nonnegative_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, default))
        return value if value >= 0 else default
    except (TypeError, ValueError):
        return default


def phase_budget_seconds(agent_name: str) -> int:
    """读取阶段秒数；0 关闭该阶段限时，负数或非法配置使用默认值。"""
    default = DEFAULT_PHASE_SECONDS.get(agent_name, 300)
    key = f"RESEARCH_BUDGET_{agent_name.upper()}_SECONDS"
    return _nonnegative_int(key, default)


def total_budget_seconds() -> int:
    """整道研究任务累计秒数；0 关闭总时长限制，仍保留耗时记账。"""
    return _nonnegative_int("RESEARCH_TOTAL_BUDGET_SECONDS", 0)


def max_llm_tokens() -> int:
    """研究累计 token 上限；0 表示不限制，仍保留消耗统计。"""
    try:
        return max(0, int(os.getenv("RESEARCH_MAX_LLM_TOKENS", "0")))
    except (TypeError, ValueError):
        return 0
