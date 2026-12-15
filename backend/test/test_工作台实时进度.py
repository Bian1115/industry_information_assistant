"""阶段中途可见计数、检查点隔离与旧进度淘汰。"""
import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from eval.tests.test_单主链路图 import make_agents, passthrough_stage
from langgraph.checkpoint.memory import InMemorySaver
from service.deep_research_v2.graph import build_graph, graph_config, pack_state
from service.deep_research_v2.state import create_initial_state
from service.deep_research_v2.progress import pending_progress


class ProgressApiTests(unittest.TestCase):
    def test_live_counts_do_not_overwrite_resume_draft(self):
        import copy
        state={'pending_nodes':['research'],'draft':{'facts':[{'id':'f1'}],'node_attempts':{}}}
        before=copy.deepcopy(state)
        result=pending_progress(state,{'node':'research','attempt':1,'progress':{'facts':8,'queries':3,'sources':2,'references':0}})
        self.assertEqual(result['counts']['facts'],8)
        self.assertEqual(state,before)


    def test_first_stage_before_any_commit_has_no_node_attempts(self):
        # 2026-12-13 页面验收：研究刚开始时底稿没有 node_attempts，工作台刷新曾返回 500。
        state={'pending_nodes':['research'],'draft':{'facts':[]}}
        result=pending_progress(state,{'node':'research','attempt':1,'progress':{'facts':2,'queries':1,'sources':1,'references':0}})
        self.assertEqual(result['counts']['facts'],2)

class LiveGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_counts_visible_while_scout_has_not_committed(self):
        release = asyncio.Event()
        observed = asyncio.Event()
        events = []

        class Scout:
            async def process(self, state):
                state['search_budget'] = {'queries': [{'query': 'q'}]}
                state['raw_sources'] = [{'id': 's1', 'content': '正文'}]
                state['facts'] = [{'id': 'f1'}]
                page = state['_stage_item'].child('webpage', '测试原文')
                page.emit(state, 'item_started', title='测试原文')
                page.emit(state, 'item_completed', document_id='s1')
                page.child('evidence', 'f1').emit(state, 'content_completed', evidence_id='f1', content='原文证据')
                await release.wait()
                return state

        graph = build_graph(make_agents(scout=Scout()), InMemorySaver(),
                            task_id='progress-test', user_id='u', session_id='s',
                            execute_stage=passthrough_stage)
        config = graph_config('progress-test')

        async def consume():
            async for event in graph.astream(pack_state(create_initial_state('q', 's', ['who.int'])),
                                             config=config, stream_mode='custom', durability='sync'):
                events.append(event)
                if event.get('item_type') == 'evidence':
                    observed.set()

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(observed.wait(), 5)
            snapshot = await graph.aget_state(config)
            self.assertEqual(snapshot.values['research']['facts'], [])
            self.assertEqual(snapshot.next, ('research',))
            state = {'pending_nodes': list(snapshot.next), 'draft': snapshot.values['research']}
            live = next(e["payload"] for e in events
                        if e["item_type"] == "stage" and e["payload"].get("node") == "research")
            self.assertEqual(pending_progress(state, live)['counts'], {
                'queries': 0, 'sources': 0, 'facts': 0, 'references': 0})
            self.assertEqual(events[-1]["payload"]["evidence_id"], 'f1')
            # 事件保存的是数值快照，后续执行不会更改历史观察。
            release.set()
            await asyncio.wait_for(task, 5)
            saved = await graph.aget_state(config)
            self.assertEqual(len(saved.values['research']['facts']), 1)
            self.assertIsNone(pending_progress({'pending_nodes': [], 'draft': saved.values['research']}, live))
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
