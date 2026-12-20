"""Writer 的论断与原文引用声明；不进行事实支持性核验。"""

from copy import deepcopy
import json
from typing import Any, Mapping

from .evidence import build_evidence_view
from service.web_document import resolve_sentences


CLAIM_INSTRUCTIONS = """必须返回claims数组，覆盖正文所有需外部证据的原子论断。
结构：{"claim":"含主体、时间、单位和限定条件的论断","report_quote":"逐字复制本次正文完整段落或表格行，保留行内引用","evidence_ids":["输入facts中已有id"]}。
只引用提供的事实及supporting_quotes，不编造ID或URL；每条论断必须有对应原文支持。保留矛盾和不确定性。
正文行内引用必须使用该证据的source_url。evidence_ids由程序解析为真实摘录，不返回原文或句号。
无证据的论断保留claims并用空evidence_ids，不能隐瞒未核验论断。"""


SYNTHESIS_CLAIM_INSTRUCTIONS = """## 首尾论断的章节依据（claims）
claims 覆盖执行摘要、核心结论和未来展望中需要外部证据的原子事实论断。
每项返回 claim、report_quote、source_claim_ids：
- report_quote 是本次首尾输出中包含论断的完整原段落，逐字复制并保留行内引用。
- source_claim_ids 引用本次章节论断索引中的编号，例如 ["C1", "C2"]；综合多条论断时列出所有依据。编号只在本次调用有效，不得引用历史调用中的编号。
- 依据编号必须与本次输出实际表达的论断对应，保留主体、时间、数值、单位、范围和限定条件；不能因为共享一个段落就引用该段的其他无关论断。
- 只能归纳章节中已有事实，不新增数据、来源、已完成的验证或提高结论确定性；章节未解决的问题继续保留不确定性。
- 本次没有提供来源原文或原句编号，不返回 document_id、sentence_ids 或假设证据编号。程序根据章节已有论断解析证据，再按配置核验；章节依据和继承编号均不代表核验通过。
- 找不到章节依据时保留论断并返回 source_claim_ids: []；没有外部事实时返回 claims: []。不要重复收集章节正文的论断。
"""


def build_synthesis_claim_index(state: Mapping[str, Any]) -> dict[str, dict]:
    """本次调用的章节论断快照；只索引仍能定位到当前正文的声明。

    C 编号由程序分配，不修改章节声明。原文、事实和旧首尾声明不进入索引。
    """
    drafts = state.get("draft_sections") or {}
    declared = state.get("section_claims") or {}
    result = {}
    for section in state.get("outline") or []:
        section_id = section.get("id")
        content = drafts.get(section_id)
        if not isinstance(section_id, str) or not isinstance(content, str) or not content.strip():
            continue
        for index, original in enumerate(declared.get(section_id) or []):
            if not isinstance(original, dict):
                continue
            normalized = normalize_claims([original])
            if not normalized:
                continue
            location = normalized[0].get("report_quote") or normalized[0]["claim"]
            if location not in content:
                continue
            result[f"C{len(result) + 1}"] = {
                "section_id": section_id,
                "claim_index": index,
                "declaration": {**normalized[0], "binding_errors": deepcopy(original.get("binding_errors") or [])},
            }
    return result


def format_synthesis_claim_index(index: Mapping[str, dict]) -> str:
    """模型仅接收论断编号、章节和文本；证据编号留给程序继承。"""
    return json.dumps([
        {"id": key, "section_id": item["section_id"], "claim": item["declaration"]["claim"]}
        for key, item in index.items()
    ], ensure_ascii=False, separators=(",", ":"))


def bind_synthesis_claims(
    value: Any, state: Mapping[str, Any], output_parts: list[str], *,
    claim_index: Mapping[str, dict] | None = None,
) -> list[dict]:
    """按本次章节论断编号继承证据；兼容已有的章节原段落声明。

    不读取原文、不信任模型新报的证据编号，不将继承当作支持性核验。
    """
    if not isinstance(value, list):
        return []
    claim_index = build_synthesis_claim_index(state) if claim_index is None else claim_index
    drafts = state.get("draft_sections") or {}
    sections = {section.get("id") for section in state.get("outline") or []}
    declared = state.get("section_claims") or {}
    result = []
    for raw in value:
        claims = normalize_claims([raw])
        if not claims:
            continue
        claim = claims[0]
        claim["evidence"] = []
        claim["evidence_ids"] = []
        errors, source_refs, seen_evidence = [], [], set()
        report_quote = claim.get("report_quote", "")
        if not report_quote or not any(report_quote in part for part in output_parts):
            errors.append("synthesis_report_quote_not_in_output")
        if "source_claim_ids" in raw:
            ids = raw.get("source_claim_ids")
            if not isinstance(ids, list) or not ids:
                errors.append("missing_synthesis_source_claim_ids")
                ids = []
            accepted = []
            for source_id in ids:
                if not isinstance(source_id, str) or not source_id:
                    errors.append("invalid_synthesis_source_claim_id")
                    continue
                source = claim_index.get(source_id)
                if source is None:
                    errors.append("unknown_synthesis_source_claim_id")
                    continue
                if source_id in accepted:
                    continue
                accepted.append(source_id)
                source_refs.append({"section_id": source["section_id"], "claim_index": source["claim_index"]})
                original = source["declaration"]
                errors.extend(original.get("binding_errors") or [])
                evidence = original["evidence"]
                if not evidence:
                    errors.append("synthesis_source_claim_without_evidence")
                for citation in evidence:
                    key = json.dumps(citation, ensure_ascii=False, sort_keys=True)
                    if key not in seen_evidence:
                        seen_evidence.add(key)
                        claim["evidence"].append(deepcopy(citation))
                        if citation.get("evidence_id"):
                            claim["evidence_ids"].append(citation["evidence_id"])
            claim["source_claim_ids"] = accepted
            claim["source_claim_refs"] = source_refs
            claim["binding_errors"] = list(dict.fromkeys(errors))
            result.append(claim)
            continue
        claim["binding_errors"] = ["missing_synthesis_source_claim_ids"]
        result.append(claim)
    return result


def normalize_claims(value: Any) -> list[dict]:
    """整理新输出为正文/原句编号引用，不保存模型重复输出的原句。

    缺失/非法容器兼容为 []，不据此推断正文没有事实或已完整抽取。
    未知或非法编号仍保留，留待核验器明确诊断，不推断引用有效。
    """
    result = []
    if not isinstance(value, list):
        return result
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("claim"), str):
            continue
        claim = item["claim"].strip()
        if not claim:
            continue
        ids = item.get("evidence_ids", [])
        normalized = {"claim": claim, "evidence_ids": deepcopy(ids) if isinstance(ids, list) else [],
                      "evidence": deepcopy(item.get("evidence") or [])}
        if isinstance(item.get("report_quote"), str) and item["report_quote"].strip():
            normalized["report_quote"] = item["report_quote"].strip()
        result.append(normalized)
    return result


def collect_report_claims(state: Mapping[str, Any]) -> list[dict]:
    """按正文顺序汇总当前版本，section_id 由程序赋值而非模型提供。"""
    result = []
    sections = state.get("section_claims") or {}
    for section in state.get("outline") or []:
        section_id = section.get("id")
        if not (state.get("draft_sections") or {}).get(section_id):
            continue
        result.extend({**bind_claim(item, state, section_id), "section_id": section_id}
                      for item in sections.get(section_id, []))
    result.extend({**bind_claim(item, state), "section_id": "__synthesis__"}
                  for item in state.get("synthesis_claims") or [])
    return result


def bind_claim(claim, state, section_id=None):
    from .outline_evidence import references_for_ids
    from .evidence import normalize_url
    import re
    item=deepcopy(claim)
    ids=item.get("evidence_ids") or [r.get("evidence_id") for r in item.get("evidence",[]) if r.get("evidence_id")]
    facts={f["id"]:f for f in state.get("facts",[])}
    errors=list(item.get("binding_errors") or [])
    permitted=[]
    urls={normalize_url(u) for u in re.findall(r'https?://[^\s)\]<>]+',item.get("report_quote", ""))}
    for ident in ids:
        f=facts.get(ident) if isinstance(ident,str) else None
        if not f: errors.append("unknown_evidence_id");continue
        if section_id and section_id not in f.get("related_sections",[]): errors.append("evidence_wrong_section");continue
        if normalize_url(f["source_url"]) not in urls: errors.append("evidence_url_not_cited");continue
        permitted.append(ident)
    item["evidence_ids"]=permitted
    item["evidence"]=references_for_ids(state,permitted)
    item["binding_errors"]=list(dict.fromkeys(errors))
    return item


def format_claim_evidence(state, fact_ids=None):
    """Writer唯一材料格式：按ID选择状态内事实及其逐字摘录。"""
    from .outline_evidence import fact_prompt_view, validated_facts
    return json.dumps({"facts": [fact_prompt_view(fact) for fact in validated_facts(state, fact_ids)]},
                      ensure_ascii=False, separators=(",", ":"))


def format_section_revision_evidence(state, section_id, fact_ids=None):
    from .outline_evidence import validated_facts
    ids=[f["id"] for f in validated_facts(state) if section_id in f["related_sections"]]
    return format_claim_evidence(state,ids)
