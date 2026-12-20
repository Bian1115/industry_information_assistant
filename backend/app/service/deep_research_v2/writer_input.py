"""后端为 Writer 选择本次材料；不读取对话历史，不生成章节要点。"""
from copy import deepcopy
import hashlib
import json

TEMPLATE_VERSION = "显式写作与自主修订-v1"


def render(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def outline_view(state):
    return [{k: s[k] for k in ("id", "title", "description", "requirement_ids") if k in s}
            for s in state.get("outline") or []]


def requirements(state, section_id=None):
    contract = state.get("research_contract") or {}
    section = next((s for s in state.get("outline", []) if s["id"] == section_id), {})
    explicit = contract.get("explicit_requirements") or []
    if section_id:
        explicit = [r for r in explicit if r.get("id") in section.get("requirement_ids", [])]
    return {"当前问题": (state.get("session_task") or {}).get("resolved_query") or state.get("query", ""),
            "约束": state.get("active_constraints") or {},
            "研究要求": {k: contract[k] for k in ("language", "output_format", "time_range", "geography", "required_entities", "critical_questions") if k in contract},
            "显式要求": explicit,
            "修改要求": state.get("revision_instructions") or contract.get("followup_instructions") or []}


def chapters(state, before=None):
    result = []
    for section in state.get("outline") or []:
        if section["id"] == before:
            break
        body = (state.get("draft_sections") or {}).get(section["id"], "")
        if body.strip():
            result.append({"id": section["id"], "title": section.get("title", ""), "content": body})
    return result


def build_section_input(state, section_id):
    return {"大纲": outline_view(state), "前序章节": chapters(state, section_id),
            "材料规则": "前序正文用于衔接和统一口径，不替代当前章原文证据。"}


def build_synthesis_input(state):
    return {"已写章节": chapters(state)}


def build_revision_input(state, feedback):
    return {"全部章节": chapters(state), "大纲": outline_view(state),
            "有效要求": requirements(state), "修改意见": feedback}


def revision_identity(state, feedback):
    data = {"version": TEMPLATE_VERSION, "input": build_revision_input(state, feedback),
            "facts": state.get("facts", []), "sources": state.get("raw_sources", []),
            "claims": state.get("section_claims", {}), "synthesis": state.get("report_synthesis", {})}
    return hashlib.sha256(render(data).encode()).hexdigest()


def revision_feedback(state, user_edit=False):
    result = deepcopy(state.get("critic_feedback") or [])
    if user_edit:
        result.append({"issue_id": "user_edit", "description": state.get("original_query") or state["query"],
                       "modification": state.get("revision_instructions") or state.get("original_query") or state["query"]})
    if not result and state.get("quality_review_summary"):
        result.append({"issue_id": "review_summary", "description": state["quality_review_summary"],
                       "modification": state["quality_review_summary"]})
    for issue in result:
        search = (state.get("issue_search_results") or {}).get(issue["issue_id"])
        if search:
            issue["supplementary_search"] = search
    return result


def revision_evidence_ids(state, feedback):
    """已有论断证据加意见涉及章节的补充事实；范围不约束模型选择修改章节。"""
    ids = {i for claims in (state.get("section_claims") or {}).values() for c in claims
           for i in (c.get("evidence_ids") or [r.get("evidence_id") for r in c.get("evidence", [])]) if i}
    targets = {s for issue in feedback for s in issue.get("resolved_section_ids", [])}
    global_issue = any(not i.get("resolved_section_ids") or "__synthesis__" in i.get("resolved_section_ids", []) for i in feedback)
    ids.update(f["id"] for f in state.get("facts", [])
               if global_issue or targets.intersection(f.get("related_sections", [])))
    return sorted(ids)
