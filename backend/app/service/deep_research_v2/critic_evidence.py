"""为报告复审回读全部现有论断的引用片段，不重新检索或执行支持性核验。"""

from copy import deepcopy
import hashlib
import json



async def build_critic_evidence(state):
    report = str(state.get("final_report") or "")
    report_hash = hashlib.sha256(report.encode()).hexdigest()
    extraction = state.get("report_claim_extraction") or {}
    current_extraction = extraction.get("report_sha256") == report_hash
    claims = (state.get("report_verification_claims") or []) if current_extraction else (state.get("claims") or [])
    audit = state.get("citation_verification") or {}
    current_audit = audit.get("report_sha256") == report_hash
    audit_rows = {row.get("claim_id"): row for row in audit.get("claims") or []} if current_audit else {}
    packet = {
        "report_sha256": report_hash,
        "claim_scope": "final_report_extracted_claims" if current_extraction else "writer_declared_claims_only",
        "extraction_status": "stale" if extraction.get("report_sha256") and not current_extraction else
                             extraction.get("status", "not_executed"),
        "all_claims_extracted": False,
        "verification_status": audit.get("status", "not_executed") if current_audit else "not_current",
        "claims": [], "excerpts": [],
        "instruction": "全部现有论断及引用原文仅供理解报告和复审旧问题；无片段或未核验不能推断为支持。独立抽取也不保证没有遗漏。",
    }
    documents = {}
    for source in state.get("raw_sources") or []:
        if source.get("document_id"):
            documents.setdefault(source["document_id"], []).append(source)
    resolved_cache, excerpt_ids = {}, {}

    async def read_reference(ref):
        key = json.dumps(ref, ensure_ascii=False, sort_keys=True)
        if key in resolved_cache:
            return resolved_cache[key]
        if not isinstance(ref, dict):
            return [], ["invalid_citation_structure"]
        try:
            from .outline_evidence import references_for_ids
            values = references_for_ids(state, [ref.get("evidence_id")])
            errors = [] if values else ["citation_excerpt_unavailable"]
        except (ValueError, KeyError, TypeError):
            values, errors = [], ["citation_excerpt_unavailable"]
        resolved_cache[key] = values, errors
        return values, errors

    for index, claim in enumerate(claims, 1):
        row = {key: deepcopy(claim[key]) for key in
               ("claim", "report_quote", "section_id", "report_start", "report_end", "assertion_kind", "citation_urls")
               if key in claim}
        row["claim_id"] = claim.get("claim_id") or f"writer_claim_{index}"
        quote = claim.get("report_quote") or claim.get("claim") or ""
        row["located_in_current_report"] = bool(quote and quote in report)
        row["binding_errors"] = list(claim.get("binding_errors") or [])
        row["evidence_ids"], row["unavailable_references"] = [], []
        checked = audit_rows.get(claim.get("claim_id"), {})
        if checked.get("claim") == claim.get("claim"):
            row["verification_status"] = checked.get("status", "not_executed")
        else:
            row["verification_status"] = "not_executed"
        for ref in claim.get("evidence") or []:
            excerpts, errors = await read_reference(ref)
            if errors:
                row["unavailable_references"].append({"reference": deepcopy(ref), "errors": errors})
            for excerpt in excerpts:
                value = {key: deepcopy(excerpt[key]) for key in
                         ("document_id", "source_id", "source_url", "source_title", "sentence_ids",
                          "evidence_unit_ids", "source_spans", "unit_type", "quote", "sentence_selection") if key in excerpt}
                identity = json.dumps(value, ensure_ascii=False, sort_keys=True)
                if identity not in excerpt_ids:
                    ident = f"excerpt_{len(excerpt_ids) + 1}"
                    excerpt_ids[identity] = ident
                    packet["excerpts"].append({"evidence_id": ident, **value})
                if excerpt_ids[identity] not in row["evidence_ids"]:
                    row["evidence_ids"].append(excerpt_ids[identity])
        packet["claims"].append(row)
    packet["claims_count"] = len(packet["claims"])
    packet["excerpts_count"] = len(packet["excerpts"])
    return packet
