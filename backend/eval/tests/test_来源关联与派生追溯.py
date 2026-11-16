"""单份原文、按需证据视图和派生输入追溯的离线回归。"""

import copy
import hashlib
import json
import logging
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

from service.deep_research_v2.evidence import (
    normalize_evidence_state, fact_views, build_evidence_view,
    data_point_views,
)
from service.deep_research_v2.quality_pipeline import (
    bind_verified_evidence,
    evaluate_report_gate, evidence_fingerprint,
)
from service.deep_research_v2.deterministic_analysis import run_deterministic_analysis
from service.deep_research_v2.agents.scout import DeepScout
from service.deep_research_v2.agents.writer import LeadWriter


URL = "https://example.gov.cn/report"
NEWS_URL = "https://news.example.org/report"


def state_fixture():
    state = {
        "raw_sources": [
            {"id": "s1", "url": URL, "title": "官方报告", "content": "期初100，期末121。", "source_type": "official"},
            {"id": "s2", "url": NEWS_URL, "title": "新闻", "content": "期末121。", "source_type": "news"},
        ],
        "facts": [{"id": "f1", "source_id": "s1", "content": "期初100。", "related_sections": ["sec_1"]}],
        "data_points": [
            {"id": "dp1", "source_id": "s1", "entity": "甲", "name": "期初", "value": 100, "year": 2022},
            {"id": "dp2", "source_id": "s2", "entity": "甲", "name": "期末", "value": 121, "year": 2024},
        ],
        "research_contract": {"required_entities": ["甲"], "required_calculations": [
            {"id": "cagr", "type": "cagr", "inputs": ["期初", "期末"], "output": "增长率"},
        ]},
        "allowed_domains": ["example.gov.cn", "news.example.org"],
        "final_report": f"期初100（[官方报告]({URL})）。",
    }
    from service.web_document import index_document, sentence_records
    from service.deep_research_v2.outline_evidence import merge_proposals
    state['outline']=[{'id':'sec_1'}]; state['facts']=[]
    for i,source in enumerate(state['raw_sources'],1):
        source.update(index_document(source['content'],source['url']), extraction_status='completed')
        merge_proposals(state,source,[{'content':source['content'],'sentence_ids':['s000001'],'related_sections':['sec_1']}],
                        sentence_records(source),{'extracted_at':'test'})
        state['facts'][-1]['id']=f'f{i}'
        state['data_points'][i-1]['fact_id']=f'f{i}'
    return state







class DerivedProvenanceTests(unittest.TestCase):
    def test_cagr_separates_calculation_status_from_minimum_input_source_tier(self):
        for kind, expected in (("official", "primary"), ("news", "secondary")):
            with self.subTest(kind=kind):
                state = state_fixture()
                state["raw_sources"][1]["source_type"] = kind
                point = run_deterministic_analysis(state)["derived_points"][0]
                self.assertAlmostEqual(point["value"], 10.0)
                self.assertEqual(point["origin"], "derived")
                self.assertEqual(point["input_point_ids"], ["dp1", "dp2"])
                self.assertEqual(point["calculation_status"], "passed")
                self.assertTrue(point["formula"])
                self.assertTrue(point["reader_verified"])
                self.assertEqual(point["source_tier"], expected)

    def test_missing_fact_does_not_become_primary_because_arithmetic_passed(self):
        state = state_fixture()
        state["facts"] = state["facts"][:1]
        point = run_deterministic_analysis(state)["derived_points"][0]
        self.assertEqual(point["calculation_status"], "passed")
        self.assertFalse(point["reader_verified"])
        self.assertEqual(point["source_tier"], "low")
        bind_verified_evidence(state)
        self.assertEqual([p["id"] for p in state["data_points"]], ["dp1"])

    def test_news_calculation_preserves_derived_source_tier(self):
        state = state_fixture()
        run_deterministic_analysis(state)
        growth = next(p for p in data_point_views(state) if p["name"] == "增长率")
        self.assertEqual(growth["source_tier"], "secondary")
        state["raw_sources"][1]["source_type"] = "official"
        growth = next(p for p in data_point_views(state) if p["name"] == "增长率")
        self.assertEqual(growth["source_tier"], "primary")

    def test_legacy_marker_cannot_self_authorize_and_missing_input_or_cycle_is_rejected(self):
        for inputs in ([], ["missing"], ["derived"]):
            with self.subTest(inputs=inputs):
                state = state_fixture()
                state["data_points"].append({"id": "derived", "source": "deterministic_calculation",
                    "reader_verified": True, "source_tier": "primary", "input_point_ids": inputs,
                    "calculation_status": "passed", "formula": "x*2"})
                point = data_point_views(state)[-1]
                self.assertFalse(point["reader_verified"])
                self.assertEqual(point["source_tier"], "low")

    def test_nested_derivation_tracks_weakest_input_and_duplicate_ids_are_rejected(self):
        state = state_fixture()
        first = run_deterministic_analysis(state)["derived_points"][0]
        state["data_points"].append({"id": "nested", "origin": "derived", "input_point_ids": [first["id"]],
                                     "calculation_status": "passed", "formula": "x*2"})
        self.assertEqual(data_point_views(state)[-1]["source_tier"], "secondary")
        state["data_points"].append(copy.deepcopy(state["data_points"][1]))
        nested = next(p for p in data_point_views(state) if p["id"] == "nested")
        self.assertFalse(nested["reader_verified"])

    def test_weighted_score_and_ranking_capture_all_inputs_and_do_not_duplicate_on_rerun(self):
        state = state_fixture()
        state["data_points"][1].update(entity="乙", name="期初")
        state["research_contract"].update(required_entities=["甲", "乙"], required_calculations=[
            {"id": "score", "type": "weighted_score", "weights": {"期初": 1.0}, "output": "得分"},
            {"id": "rank", "type": "ranking", "inputs": ["得分"], "output": "排名"},
        ])
        first = run_deterministic_analysis(state)["derived_points"]
        scores = [p for p in first if p["name"] == "得分"]
        ranks = [p for p in first if p["name"] == "排名"]
        self.assertEqual([p["input_point_ids"] for p in scores], [["dp1"], ["dp2"]])
        for rank in ranks:
            self.assertEqual(set(rank["input_point_ids"]), {p["id"] for p in scores})
            self.assertEqual(rank["source_tier"], "secondary")
        second = run_deterministic_analysis(state)["derived_points"]
        self.assertEqual(first, second)
        self.assertEqual(len(state["data_points"]), 6)


# 本地知识库检索已随"仅指定网站"模式退出主链路：Scout 不再产生 local:// 结果，
# 对应的本地分块落库用例一并删除，而不是改成永远跳过的空壳测试。


if __name__ == "__main__":
    unittest.main()
