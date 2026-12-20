"""原文单份保存、事实关联及按需证据视图；不持久化派生账本。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Dict, Mapping
from urllib.parse import urlsplit, urlunsplit

from service.web_document import resolve_sentences, source_available


PRIMARY_SOURCE_TYPES = {"official", "academic", "report", "filing", "regulator"}
LOW_QUALITY_DOMAINS = {
    "docin.com", "doc88.com", "book118.com", "360doc.com", "360doc.cn",
    "toutiao.com", "m.toutiao.com", "csdn.net", "download.csdn.net",
    "zhihu.com", "sohu.com", "jianhu.com", "baijiahao.baidu.com",
}
TIER_RANK = {"low": 0, "secondary": 1, "primary": 2}


def normalize_url(value: Any) -> str:
    try:
        parts = urlsplit(str(value or "").strip())
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            return ""
        host = parts.hostname.lower()
        if parts.port:
            host += f":{parts.port}"
        return urlunsplit((parts.scheme.lower(), host, parts.path.rstrip("/") or "/", parts.query, ""))
    except ValueError:
        return ""


def source_key(value: Any) -> str:
    raw = str(value or "").strip()
    return raw if raw.startswith("local://") else normalize_url(raw)


def source_tier(source_type: Any, url: Any) -> str:
    kind = str(source_type or "").strip().lower()
    host = (urlsplit(str(url or "")).hostname or "").lower()
    if any(host == domain or host.endswith(f".{domain}") for domain in LOW_QUALITY_DOMAINS):
        return "low"
    if kind in PRIMARY_SOURCE_TYPES or host.endswith(".gov.cn") or host.endswith(".edu.cn"):
        return "primary"
    return "secondary"


def _records(state: Mapping[str, Any], field: str):
    return [item for item in state.get(field, []) or [] if isinstance(item, dict)]


def source_indexes(state: Mapping[str, Any]):
    by_id, by_url = {}, {}
    for source in _records(state, "raw_sources"):
        if source.get("id"):
            by_id[str(source["id"])] = source
        key = source_key(source.get("url") or source.get("source_url"))
        if key:
            by_url[key] = source
    return by_id, by_url


def resolve_source(record: Mapping[str, Any], indexes):
    """显式 source_id 不存在或与 URL 冲突时拒绝回退，防止错绑。"""
    by_id, by_url = indexes
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    source_id = record.get("source_id") or metadata.get("source_id")
    key = source_key(record.get("source_url") or record.get("source"))
    if source_id:
        source = by_id.get(str(source_id))
        if source and key and key != source_key(source.get("url") or source.get("source_url")):
            return None
        return source
    return by_url.get(key)


def normalize_evidence_state(state):
    from .outline_evidence import validated_facts
    validated_facts(state)


def fact_views(state, *, verified_only=False):
    from .outline_evidence import validated_facts
    sources = {s["id"]: s for s in state.get("raw_sources", [])}
    return [{**f, "reader_verified": True, "source_name": f.get("source_title", ""),
             "source_tier": source_tier(sources[f["source_id"]].get("source_type"), f["source_url"])} for f in validated_facts(state)]


def build_evidence_view(state):
    return [{**f, "evidence_id": f["id"], "claim_id": f["id"], "claim": f["content"],
             "excerpt": "\n".join(q["text"] for q in f["supporting_quotes"]),
             "original_sentences": f["supporting_quotes"]} for f in fact_views(state)]


def is_derived(point: Mapping[str, Any]) -> bool:
    return point.get("origin") == "derived" or point.get("source") == "deterministic_calculation"


def data_point_views(state: Mapping[str, Any]):
    """递归追溯派生数据输入；缺失、重复 ID、循环或未验证来源均不能升级。"""
    points = _records(state, "data_points")
    counts = Counter(str(p.get("id")) for p in points if p.get("id"))
    by_id = {str(p["id"]): p for p in points if p.get("id") and counts[str(p["id"])] == 1}
    indexes = source_indexes(state)
    # 兼容迁移前来源类型仍存于 facts 的状态。
    verified_facts = fact_views(state, verified_only=True)
    tiers = {source_key(f["source_url"]): f["source_tier"] for f in verified_facts}
    fact_sources = {str(f["id"]): f["source_id"] for f in verified_facts}
    cache = {}

    def resolve(point, visiting):
        ident = str(point.get("id") or "")
        if ident and ident in visiting:
            return {**point, "reader_verified": False, "source_tier": "low"}
        if ident in cache:
            return cache[ident]
        view = dict(point)
        if is_derived(point):
            inputs = point.get("input_point_ids")
            input_ids = [str(i) for i in inputs] if isinstance(inputs, list) else []
            resolved = [resolve(by_id[i], visiting | {ident}) for i in input_ids if i in by_id]
            valid = bool(point.get("calculation_status") == "passed" and point.get("formula")
                         and input_ids and len(resolved) == len(input_ids)
                         and all(p.get("reader_verified") for p in resolved))
            view.update(origin="derived", reader_verified=valid,
                        source_tier=min((p["source_tier"] for p in resolved), key=TIER_RANK.get) if valid else "low")
        else:
            source = resolve_source(point, indexes)
            valid = bool(source and source_key(source.get("url") or source.get("source_url"))
                         and source_available(source))
            if valid and source.get("document_version"):
                valid = fact_sources.get(str(point.get("fact_id") or "")) == source.get("id")
            url = (source or {}).get("url") or (source or {}).get("source_url")
            tier = source_tier((source or {}).get("source_type"), url)
            view.update(reader_verified=valid,
                        source_tier=tiers.get(source_key(url), tier) if valid else "low")
            if valid:
                view["source_id"] = source.get("id")
        if ident and counts[ident] == 1:
            cache[ident] = view
        return view

    return [resolve(point, set()) for point in points]
