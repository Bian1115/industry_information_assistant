"""验证模型自主选择的修改范围，在候选状态中应用整章替换。"""
from copy import deepcopy
from hashlib import sha256
from .issue_workflow import evidence_lookup
from .writer_claims import normalize_claims, bind_claim

REVISION_INSTRUCTIONS = '''阅读全部章节与意见，自行选择需要修改的章节。只返回JSON。
revised_sections数组每项含section_id、content（完整修订章）、claims（覆盖完整修订章）。
不返回未修改章节，不新增、删除或重排章节。前后章是参考，不是新增事实的原文证据。
issue_responses必须逐项覆盖所有意见，每项包含issue_id、status(addressed/unable_to_address/disputed)、
locations数组（section_id、revised_quote，逐字定位在合并后的正文）、change_description、
evidence数组（每项evidence_ids）、evidence_summary、remaining_gaps、acceptance_check。
一条意见可以涉及多章，必须列出全部修改位置。纯格式或逻辑修改允许evidence为空。
change_description、evidence_summary、remaining_gaps、acceptance_check都必须是非空字符串。
没有剩余缺口时remaining_gaps填写“无”，不得返回数组或null。
无法处理时说明缺口；有依据维持原文时用disputed，不能声称完成。
只有首尾需要处理的意见使用status=deferred_to_synthesis，并说明原因，locations允许为空。
涉及首尾与正文的意见先处理正文，设置requires_synthesis=true，首尾处理后才复审。
'''


def apply_revision(state, result, feedback, packet):
    if not isinstance(result, dict) or not isinstance(result.get("revised_sections"), list):
        raise ValueError("修订输出缺少revised_sections数组")
    if not isinstance(result.get("issue_responses"), list):
        raise ValueError("修订输出缺少issue_responses数组")
    proposal = deepcopy({k: v for k, v in state.items() if not k.startswith("_")})
    proposal.update({k: v for k, v in state.items() if k.startswith("_")})
    drafts = proposal.setdefault("draft_sections", {})
    allowed = {s["id"] for s in proposal.get("outline", [])}
    facts = {f["id"]: f for f in proposal.get("facts", [])}
    shown = {f["id"] for f in packet.get("facts", [])}
    changed = set()
    for row in result["revised_sections"]:
        if not isinstance(row, dict) or row.get("section_id") not in allowed:
            raise ValueError("修订章节ID不存在")
        sid = row["section_id"]
        if sid in changed or sid not in drafts:
            raise ValueError("修订章节ID重复或没有原正文")
        if not isinstance(row.get("content"), str) or not row["content"].strip() or not isinstance(row.get("claims"), list):
            raise ValueError("修订正文或claims无效")
        normalized = normalize_claims(row["claims"])
        if len(normalized) != len(row["claims"]):
            raise ValueError("修订claims包含无效项")
        for claim in normalized:
            if not set(claim.get("evidence_ids", [])).issubset(shown):
                raise ValueError("修订引用了本次未展示的证据")
            if not claim.get("report_quote") or claim["report_quote"] not in row["content"]:
                raise ValueError("修订论断不能定位到新正文")
            # 模型跨章复用已展示证据，程序记录新的事实-章节关联，供后续核验使用。
            for ident in claim.get("evidence_ids", []):
                if sid not in facts[ident]["related_sections"]:
                    facts[ident]["related_sections"].append(sid)
            bound = bind_claim(claim, proposal, sid)
            if bound.get("binding_errors"):
                raise ValueError("修订论断证据绑定无效")
        drafts[sid] = row["content"]
        proposal.setdefault("section_claims", {})[sid] = [bind_claim(c, proposal, sid) for c in normalized]
        changed.add(sid)
    expected = {i["issue_id"] for i in feedback}
    responses = result["issue_responses"]
    if any(not isinstance(r, dict) for r in responses) or len(responses) != len(expected) or {r.get("issue_id") for r in responses} != expected:
        raise ValueError("修订意见回应缺失或重复")
    lookup = evidence_lookup(packet)
    records, deferred = [], []
    for response in responses:
        row = deepcopy(response)
        if row.get("status") not in {"addressed", "unable_to_address", "disputed", "deferred_to_synthesis"}:
            raise ValueError("修订意见状态无效")
        for field in ("change_description", "evidence_summary", "remaining_gaps", "acceptance_check"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError("修订意见回应缺少" + field)
        locations = row.get("locations")
        if not isinstance(locations, list) or (row["status"] in {"addressed", "disputed"} and not locations):
            raise ValueError("修订回应缺少定位")
        for loc in locations:
            if not isinstance(loc, dict) or loc.get("section_id") not in drafts or not isinstance(loc.get("revised_quote"), str) or not loc["revised_quote"] or loc["revised_quote"] not in drafts[loc["section_id"]]:
                raise ValueError("修订回应无法定位到正文")
        refs = row.get("evidence")
        if not isinstance(refs, list):
            raise ValueError("意见证据必须为数组")
        excerpts = []
        for ref in refs:
            if not isinstance(ref, dict) or set(ref) != {"evidence_ids"} or not isinstance(ref["evidence_ids"], list) or not ref["evidence_ids"]:
                raise ValueError("意见证据结构无效")
            for ident in ref["evidence_ids"]:
                if not isinstance(ident, str) or (None, "evidence_ids", ident) not in lookup:
                    raise ValueError("意见引用未展示证据")
                excerpts.append(deepcopy(lookup[(None, "evidence_ids", ident)]))
        if row["status"] == "deferred_to_synthesis" or row.get("requires_synthesis"):
            deferred.append(next(deepcopy(i) for i in feedback if i["issue_id"] == row["issue_id"]))
            row["status"] = "deferred_to_synthesis"
        row.update(iteration=int(state.get("iteration", 0)), evidence_excerpts=excerpts,
                   content_hashes={loc["section_id"]: sha256(drafts[loc["section_id"]].encode()).hexdigest() for loc in locations})
        records.append(row)
    proposal["writer_feedback_responses"] = records
    proposal["writer_synthesis_feedback"] = deferred
    for issue in proposal.get("critic_feedback", []):
        issue["writer_status"] = next(r["status"] for r in records if r["issue_id"] == issue["issue_id"])
    for section in proposal.get("outline", []):
        if section["id"] in changed:
            section["status"] = "drafted"
    return proposal, sorted(changed)


def record_synthesis_responses(state, result, feedback, claim_index):
    """按实际转交意见验证首尾回应，不改动审核时的原章节定位。"""
    from .issue_workflow import record_writer_responses
    temporary = deepcopy({k: v for k, v in state.items() if not k.startswith("_")})
    temporary["critic_feedback"] = [{**deepcopy(i), "resolved_section_ids": ["__synthesis__"]} for i in feedback]
    temporary["writer_revision_records"] = []
    head = state.get("report_synthesis", {})
    # 只允许定位首尾，不能用章节正文冒充首尾修改。
    content = "\n".join([str(head.get("executive_summary", "")),
        *[c.get("text", "") if isinstance(c, dict) else str(c) for c in head.get("conclusions", [])],
        str(head.get("outlook", ""))])
    rows = record_writer_responses(temporary, "__synthesis__", content, result,
                                   {"source_claim_index": claim_index})
    for row in rows:
        target = next(r for r in state["writer_feedback_responses"] if r["issue_id"] == row["issue_id"])
        target["synthesis_response"] = row
        target["status"] = row["status"]
        for issue in state.get("critic_feedback", []):
            if issue["issue_id"] == row["issue_id"]:
                issue["writer_status"] = row["status"]
    state["writer_synthesis_feedback"] = []
