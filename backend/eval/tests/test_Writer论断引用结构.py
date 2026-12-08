"""Writer 引用声明的离线契约与生命周期回归；不调用模型或网络。"""

import json
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import UUID

APP_DIR = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP_DIR))

from service.deep_research_v2.agents.writer import LeadWriter
from service.deep_research_v2.delivery import build_complete_event
from service.deep_research_v2.graph import pack_state
from service.deep_research_v2.state import create_initial_state, reopen_sections_for_rewrite
from service.web_document import index_document
from service.deep_research_v2.citation_verification import _claims_for_stage, verify_stage_citations
from service.deep_research_v2.writer_claims import (
    collect_report_claims, format_claim_evidence, normalize_claims,
)


URL = "https://official.example.cn/report"
ORIGINAL = "2025年，公司实现营业收入100亿元，同比增长12%。"
DOCUMENT = index_document(ORIGINAL, URL)["document_id"]


def claim(text="公司2025年营业收入为100亿元", document_id=DOCUMENT, sentence_ids=None):
    return {"claim":text,"evidence_ids":["fact_001"] if document_id==DOCUMENT else ["invalid"],
            "report_quote":f"{text}。[年度报告]({URL})"}


def make_state():
    state = create_initial_state("分析公司表现", "test-session", ["official.example.cn"])
    state["outline"] = [
        {"id": "sec_1", "title": "收入", "status": "pending"},
        {"id": "sec_2", "title": "风险", "status": "pending"},
    ]
    state["raw_sources"] = [{
        "id": "source_001", "url": URL, "title": "年度报告", "content": ORIGINAL,
        "body_quality": {"status": "passed"}, **index_document(ORIGINAL, URL),
    }]
    from service.deep_research_v2.outline_evidence import merge_proposals
    from service.web_document import sentence_records
    state["raw_sources"][0]["extraction_status"]="completed"
    merge_proposals(state,state["raw_sources"][0],[{"content":"这是提炼后的事实摘要，不能当作来源原句",
        "sentence_ids":["s000001"],"related_sections":["sec_1","sec_2"]}],
        sentence_records(state["raw_sources"][0]),{"extracted_at":"test"})
    state["facts"][0]["id"]="fact_001"
    return state


def make_writer(*responses):
    writer = LeadWriter.__new__(LeadWriter)
    writer.name = "LeadWriter"
    writer.logger = logging.getLogger("test.writer.claims")
    writer.call_llm = AsyncMock(side_effect=[json.dumps(r, ensure_ascii=False) for r in responses])
    writer.parse_json_response = json.loads
    return writer


def synthesis(claims=None):
    return {
        "executive_summary": "公司2025年营业收入为100亿元。",
        "conclusions": [{"id": "c_1", "text": "公司营业收入同比增长12%。"}],
        "outlook": "后续情况尚不确定。", "references": [],
        "claims": claims if claims is not None else [claim(), claim("公司营业收入同比增长12%")],
    }




class WriterLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_section_synthesis_events_and_checkpoint_preserve_claims(self):
        state = make_state()
        emitted = []
        state["_emit_event"] = emitted.append
        writer = make_writer({
            "content": f"收入为100亿元。[年度报告]({URL})", "key_points": [],
            "citations": [{"source": "年度报告", "url": URL}], "claims": [claim()],
        }, synthesis())
        await writer._write_section(state, state["outline"][0])
        await writer._synthesize_report(state)
        self.assertEqual(state["section_claims"]["sec_1"][0]["claim"], claim()["claim"])
        self.assertEqual(len(state["claims"]), 3)
        self.assertEqual(state["claims"][-1]["section_id"], "__synthesis__")
        for call in writer.call_llm.call_args_list:
            self.assertEqual(call.kwargs["max_tokens"], writer.max_tokens)
        section_prompt, synthesis_prompt = [call.kwargs["user_prompt"] for call in writer.call_llm.call_args_list]
        self.assertIn(ORIGINAL, section_prompt)
        self.assertIn("fact_001", section_prompt)
        self.assertIn('"sentence_ids"', section_prompt)
        self.assertNotIn(ORIGINAL, synthesis_prompt)
        self.assertNotIn("fact_001", synthesis_prompt)
        self.assertIn('"source_claim_ids"', synthesis_prompt)
        for kind in ("section_content", "report_draft"):
            event = next(event for event in emitted if event["type"] == kind)
            self.assertTrue(event["content"]["claims"])
        saved = json.loads(json.dumps(pack_state(state), ensure_ascii=False))
        self.assertEqual(saved["research"]["claims"], state["claims"])
        complete = build_complete_event(state, task_id="run", checkpoint_id="checkpoint")
        self.assertEqual(complete["claims"], state["claims"])
        self.assertEqual(complete["citation_verification"]["status"], "not_executed")

    async def test_revision_replaces_target_claims_and_preserves_other_sections(self):
        state = make_state()
        state["draft_sections"] = {"sec_1": "旧正文" * 150, "sec_2": "保留正文" * 100}
        state["section_claims"] = {"sec_1": [claim("过期论断")], "sec_2": [claim("保留论断")]}
        state["synthesis_claims"] = [claim("旧摘要")]
        state["critic_feedback"] = [{"issue_id": "issue_1", "resolved_section_ids": ["sec_1"], "target": {"chapter_id": "sec_1"}, "description": "修订本章", "evidence": "核对正文", "modification": "按已有材料修订本章", "requires_new_search": False}]
        text = claim("修订论断")["report_quote"]
        writer = make_writer({
            "revised_sections": [{"section_id":"sec_1", "content":text, "claims":[claim("修订论断")]}],
            "issue_responses": [{"issue_id":"issue_1", "status":"addressed",
                "locations":[{"section_id":"sec_1", "revised_quote":text}],
                "change_description":"修订本章", "evidence":[{"evidence_ids":["fact_001"]}],
                "evidence_summary":"年度原文", "remaining_gaps":"无", "acceptance_check":"已按原文修订"}]
        }, synthesis([claim("新摘要")]))
        await writer._revise_report(state)
        self.assertEqual([item["claim"] for item in state["claims"]], ["修订论断", "保留论断", "新摘要"])

    async def test_rejected_revision_does_not_replace_claims(self):
        state = make_state()
        state["draft_sections"] = {"sec_1": "旧正文" * 150, "sec_2":"另一章"}
        state["section_claims"] = {"sec_1": [claim("原论断")]}
        state["critic_feedback"] = [{"issue_id": "i", "resolved_section_ids": ["sec_1"], "target": {"chapter_id": "sec_1"}, "description": "修订本章", "evidence": "核对正文", "modification": "按已有材料修订本章", "requires_new_search": False}]
        writer = make_writer(*[{"revised_sections": [{"section_id":"sec_1", "content":"", "claims":[]}], "issue_responses":[]}] * 2)
        with self.assertRaises(ValueError):
            await writer._revise_report(state)
        self.assertEqual(state["section_claims"]["sec_1"][0]["claim"], "原论断")

    async def test_failed_synthesis_drops_old_claims_but_keeps_section_claims(self):
        state = make_state()
        state["draft_sections"] = {"sec_1": "正文"}
        state["section_claims"] = {"sec_1": [claim()]}
        state["synthesis_claims"] = [claim("旧摘要")]
        await make_writer({})._synthesize_report(state)
        self.assertEqual(state["synthesis_claims"], [])
        self.assertEqual(len(state["claims"]), 1)

    async def test_state_endpoint_exposes_claims_after_reload(self):
        from router.research_router import get_run_state
        state = make_state()
        state["claims"] = [{**claim(), "section_id": "sec_1"}]
        service = SimpleNamespace(read_state=AsyncMock(return_value={"research": state, "exists": True}))
        ident = UUID("00000000-0000-0000-0000-000000000001")
        with patch("router.research_router._owned_run"), patch(
            "router.research_router.get_research_service", return_value=service,
        ):
            result = await get_run_state(ident, SimpleNamespace(), SimpleNamespace(id=ident), object())
        self.assertEqual(result["state"]["draft"]["claims"], state["claims"])




if __name__ == "__main__":
    unittest.main()


class EvidenceIdContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_writer_evidence_is_inline_and_section_scoped(self):
        from service.deep_research_v2.outline_evidence import evidence_prompt,BEGIN,END
        state=make_state()
        packet=json.loads((await evidence_prompt(state,fact_ids=['fact_001'])).removeprefix(BEGIN).removesuffix(END))
        self.assertEqual(packet['facts'][0]['supporting_quotes'][0]['text'],ORIGINAL)
        self.assertNotIn('documents',packet)
        self.assertEqual(json.loads(format_claim_evidence(state,[])),{'facts':[]})

    async def test_final_report_cannot_borrow_an_uncited_website(self):
        from service.deep_research_v2.report_citation_inputs import report_claim_inputs
        state=make_state();state['claims']=[claim()]
        extracted={'claim_id':'r1','claim':claim()['claim'],'report_quote':claim()['report_quote'],
                   'section_id':'sec_1','citation_urls':['https://wrong.example/report'],'assertion_kind':'fact'}
        result=await report_claim_inputs(state,[extracted])
        self.assertFalse(result[0]['references']);self.assertIn('cited_source_evidence_unavailable',result[0]['binding_errors'])
        extracted['citation_urls']=[URL]
        result=await report_claim_inputs(state,[extracted])
        self.assertEqual(result[0]['references'][0]['quote'],ORIGINAL)

    async def test_final_report_missing_writer_binding_is_explicit(self):
        from service.deep_research_v2.report_citation_inputs import report_claim_inputs
        state=make_state()
        row={'claim_id':'r1','claim':'收入','report_quote':'收入','section_id':'sec_1','citation_urls':[URL]}
        result=await report_claim_inputs(state,[row])
        self.assertIn('missing_writer_evidence_binding',result[0]['binding_errors'])

    async def test_disabled_verification_never_calls_nli(self):
        with patch('service.nli_verifier.verify_claims',side_effect=AssertionError('禁止调用')):
            result=await verify_stage_citations(make_state(),'scout_facts')
        self.assertEqual(result['status'],'not_executed')
