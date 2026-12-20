"""无调用历史时从阶段入口重做章节并统一核验；模型和搜索使用替身。"""

import copy
import json
import logging
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "app"), str(Path(__file__).parent)]

from langgraph.checkpoint.memory import InMemorySaver
from service.deep_research_v2.agents.writer import LeadWriter
from service.deep_research_v2.checkpoint_events import flush_before_call
from service.deep_research_v2.graph import build_graph, graph_config, pack_state
from test_单主链路图 import make_agents, passthrough_stage
from test_Writer论断引用结构 import make_state, claim, URL, synthesis


def initial_state():
    state = make_state()
    state["outline"] = [
        {"id": f"sec_{i}", "title": f"章节{i}", "status": "pending"}
        for i in range(1, 4)
    ]
    state["facts"][0]["related_sections"]=["sec_1","sec_2","sec_3"]
    state["citation_verification_config"] = {"report_claims": True}
    return state


class Scenario:
    def __init__(self, *, fail_section=None, fail_synthesis=False):
        self.calls = Counter()
        self.fail_section = fail_section
        self.fail_synthesis = fail_synthesis
        self.failed = False
        self.verifications = []

    def writer(self, model="测试模型"):
        writer = LeadWriter.__new__(LeadWriter)
        writer.name = "LeadWriter"
        writer.model = model
        writer.logger = logging.getLogger("test.writer.checkpoints")
        writer.llm_call_count = writer.llm_total_tokens = 0
        writer.parse_json_response = json.loads

        async def call_llm(**kwargs):
            await flush_before_call()
            if "首尾" in kwargs["system_prompt"] or "主编" in kwargs["system_prompt"]:
                key = "synthesis"
            else:
                prompt = kwargs["user_prompt"]
                key = next(f"sec_{i}" for i in range(1, 4) if f"标题: 章节{i}\n" in prompt)
            self.calls[key] += 1
            if not self.failed and (key == self.fail_section or key == "synthesis" and self.fail_synthesis):
                self.failed = True
                raise RuntimeError(f"注入{key}失败")
            if key == "synthesis":
                result = synthesis()
            else:
                result = {"content": f"{key}正文：公司2025年营业收入为100亿元。[年度报告]({URL})",
                          "claims": [claim()]}
            return json.dumps(result, ensure_ascii=False)

        async def verify(state):
            self.verifications.append(copy.deepcopy(state))
            assert set(state["draft_sections"]) == {"sec_1", "sec_2", "sec_3"}
            assert state["final_report"]
            assert {c["section_id"] for c in state["claims"]} >= {"sec_1", "sec_2", "sec_3"}
            return {"status": "passed"}

        writer.call_llm = call_llm
        writer._verify_and_repair_citations = verify
        return writer


def graph_for(saver, writer, task_id="章节恢复测试"):
    return build_graph(make_agents(writer=writer), saver, task_id=task_id,
                       user_id="测试用户", session_id="测试会话", execute_stage=passthrough_stage)


async def collect(graph, value, task_id="章节恢复测试"):
    return [event async for event in graph.astream(value, graph_config(task_id),
                                                  stream_mode="custom", durability="sync")]


class WriterSectionCheckpoints(unittest.IsolatedAsyncioTestCase):
    async def test_failed_later_section_rebuilds_drafts_and_claims_without_history(self):
        saver = InMemorySaver()
        scenario = Scenario(fail_section="sec_3")
        first = graph_for(saver, scenario.writer())
        published = []
        with self.assertRaisesRegex(RuntimeError, "sec_3"):
            async for event in first.astream(pack_state(initial_state()), graph_config("章节恢复测试"),
                                             stream_mode="custom", durability="sync"):
                published.append(event)
        snapshot = await first.aget_state(graph_config("章节恢复测试"))
        self.assertEqual(snapshot.next, ("write",))
        self.assertEqual(snapshot.values["research"]["draft_sections"], {})
        self.assertEqual(scenario.verifications, [])
        stored = await saver.aget_tuple(graph_config("章节恢复测试"))
        self.assertFalse(any(channel == "__return__" for _, channel, _ in stored.pending_writes))
        self.assertEqual([e["payload"]["section_id"] for e in published
                          if (e["type"], e["item_type"]) == ("item_completed", "section")], ["sec_1", "sec_2"])

        resumed = graph_for(saver, scenario.writer())
        events = await collect(resumed, None)
        result = (await resumed.aget_state(graph_config("章节恢复测试"))).values["research"]
        self.assertEqual(scenario.calls, {"sec_1": 2, "sec_2": 2, "sec_3": 2, "synthesis": 1})
        self.assertEqual(len(scenario.verifications), 1)
        self.assertEqual(result["status"], "completed")
        for section in result["outline"]:
            self.assertNotIn("key_points", section)
        self.assertNotIn("key_points", LeadWriter._writing_context(result, "sec_3"))
        self.assertEqual(set(result["draft_sections"]), {"sec_1", "sec_2", "sec_3"})
        self.assertTrue(all(result["section_claims"][key][0]["claim"] == claim()["claim"] for key in result["draft_sections"]))
        self.assertTrue(all("evidence_ids" in result["section_claims"][key][0] for key in result["draft_sections"]))
        self.assertEqual([ref["url"] for ref in result["references"]], [URL])
        # 直接读图的事件流会看到各章重新完成，持久化消费者再按意图去重。
        self.assertEqual([e["payload"]["section_id"] for e in events
                          if (e["type"], e["item_type"]) == ("item_completed", "section")], ["sec_1", "sec_2", "sec_3"])

    async def test_failed_synthesis_rebuilds_all_sections_before_one_verification(self):
        saver = InMemorySaver()
        scenario = Scenario(fail_synthesis=True)
        with self.assertRaisesRegex(RuntimeError, "synthesis"):
            await collect(graph_for(saver, scenario.writer()), pack_state(initial_state()))
        self.assertEqual(scenario.verifications, [])
        resumed = graph_for(saver, scenario.writer())
        await collect(resumed, None)
        self.assertEqual(scenario.calls, {"sec_1": 2, "sec_2": 2, "sec_3": 2, "synthesis": 2})
        self.assertEqual(len(scenario.verifications), 1)

    async def test_new_run_does_not_reuse_another_runs_chapters(self):
        saver = InMemorySaver()
        scenario = Scenario()
        for run in ["研究甲", "研究乙"]:
            await collect(graph_for(saver, scenario.writer(), run), pack_state(initial_state()), run)
        self.assertEqual(scenario.calls, {"sec_1": 2, "sec_2": 2, "sec_3": 2, "synthesis": 2})
        self.assertEqual(len(scenario.verifications), 2)


if __name__ == "__main__":
    unittest.main()
