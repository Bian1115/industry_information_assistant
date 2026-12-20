"""Critic读状态内摘录、保留全部论断并隔离不同报告版本。"""
from copy import deepcopy
import hashlib
import json
import logging
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock,patch
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'app'),str(Path(__file__).parent)]
from service.deep_research_v2.critic_evidence import build_critic_evidence
from service.deep_research_v2.agents.critic import CriticMaster
from service.deep_research_v2.writer_claims import bind_claim
from test_Writer论断引用结构 import make_state,claim,ORIGINAL,URL


def state():
    s=make_state();s['final_report']=claim()['report_quote'];s['claims']=[dict(bind_claim(claim(),s,'sec_1'),claim_id='claim_1')]
    return s


class CriticEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_original_not_model_quote(self):
        s=state();s['claims'][0]['evidence'][0]['quote']='伪造原文'
        packet=await build_critic_evidence(s)
        self.assertEqual(packet['excerpts'][0]['quote'],ORIGINAL)
        self.assertNotIn('伪造原文',json.dumps(packet,ensure_ascii=False))

    async def test_all_claims_share_one_excerpt_without_truncation(self):
        s=state();s['claims']=[{**deepcopy(s['claims'][0]),'claim_id':f'claim_{i}'} for i in range(141)]
        packet=await build_critic_evidence(s)
        self.assertEqual(packet['claims_count'],141);self.assertEqual(packet['excerpts_count'],1)

    async def test_stale_audit_cannot_prove_current_report(self):
        s=state();s['report_claim_extraction']={'report_sha256':'old','status':'completed'}
        s['citation_verification']={'report_sha256':'old','status':'passed'}
        packet=await build_critic_evidence(s)
        self.assertEqual(packet['verification_status'],'not_current')
        self.assertEqual(packet['claim_scope'],'writer_declared_claims_only')

    async def test_current_empty_extraction_does_not_restore_writer_claims(self):
        s=state();s['report_claim_extraction']={'report_sha256':hashlib.sha256(s['final_report'].encode()).hexdigest(),'status':'completed'}
        s['report_verification_claims']=[]
        self.assertEqual((await build_critic_evidence(s))['claims'],[])

    async def test_unknown_id_is_explicit(self):
        s=state();s['claims'][0]['evidence']=[{'evidence_id':'fake'}]
        p=await build_critic_evidence(s)
        self.assertFalse(p['excerpts']);self.assertTrue(p['claims'][0]['unavailable_references'])

    async def test_permission_error_propagates(self):
        with patch('service.deep_research_v2.outline_evidence.references_for_ids',side_effect=PermissionError('owner')):
            with self.assertRaises(PermissionError):await build_critic_evidence(state())

    async def test_prompt_includes_current_bound_quotes_without_old_review(self):
        s=state();s['critic_feedback']=[{'issue_id':'OLD_REVIEW_ONLY'}]
        critic=CriticMaster.__new__(CriticMaster);critic.logger=logging.getLogger('test')
        critic.call_llm=AsyncMock(return_value=json.dumps({'issues':[],'strength_points':[], 'overall_assessment':{
            'quality_score':80,'verdict':'pass','summary':'完成','dimension_scores':{'readability':80,'comprehensiveness':80,'depth':80}}}))
        critic.parse_json_response=json.loads
        await critic._review_content(s)
        prompt=critic.call_llm.await_args.kwargs['user_prompt']
        self.assertIn(ORIGINAL,prompt);self.assertIn('excerpt_1',prompt);self.assertNotIn('OLD_REVIEW_ONLY',prompt)
