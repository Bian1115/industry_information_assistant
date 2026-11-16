"""最终报告实际引用URL与Writer绑定证据共同限定可核验摘录。"""
from .outline_evidence import references_for_ids
from .evidence import normalize_url


async def report_claim_inputs(state, claims, *, settings=None):
    declared=state.get("claims",[])
    result=[]
    for claim in claims:
        urls={normalize_url(u) for u in claim.get("citation_urls",[])}
        ids=set()
        for writer in declared:
            quote=writer.get("report_quote", "")
            if quote and (quote in claim.get("report_quote", "") or claim.get("report_quote", "") in quote):
                ids.update(writer.get("evidence_ids",[]))
        refs=[r for r in references_for_ids(state,ids) if normalize_url(r["source_url"]) in urls]
        errors=list(claim.get("binding_errors") or [])
        if not ids:errors.append("missing_writer_evidence_binding")
        if not refs:errors.append("cited_source_evidence_unavailable")
        if urls-{normalize_url(r["source_url"]) for r in refs}:errors.append("unbound_citation_url")
        claim["evidence"]=refs
        claim["evidence_ids"]=[r["evidence_id"] for r in refs]
        claim["binding_errors"]=list(dict.fromkeys(errors))
        result.append({"claim_id":claim["claim_id"],"claim":claim["claim"],
            "section":claim["section_id"],"references":refs,"binding_errors":claim["binding_errors"],
            "required_document_ids":sorted({r["document_id"] for r in refs}),
            "assertion_kind":claim.get("assertion_kind"),"report_quote":claim.get("report_quote","")})
    return result
