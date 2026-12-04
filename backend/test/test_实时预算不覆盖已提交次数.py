"""真实 PostgreSQL 分支读实时预算时，保留检查点的已提交次数。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'app'), str(Path(__file__).resolve().parents[1])]
from service.deep_research_v2 import service
from service.deep_research_v2.progress import pending_progress
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

class ProgressBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_running_attempt_does_not_hide_progress(self):
        saver = MagicMock(spec=AsyncPostgresSaver)
        saver.conn = MagicMock()
        saver.aget_tuple = AsyncMock(return_value=None)
        snapshot = SimpleNamespace(values={'research': {'graph_version': service.GRAPH_VERSION,
            'node_attempts': {'plan': 1}}}, next=('research',), tasks=(), config={})
        graph = SimpleNamespace(aget_state=AsyncMock(return_value=snapshot))
        live = {'node_attempts': {'plan': 1, 'research': 1}}
        instance = service.DeepResearchV2Service(saver)
        with patch.object(service, 'build_graph', return_value=graph), \
             patch.object(service, 'create_agents', return_value={}), \
             patch.object(service, 'StorageCoordinator') as coordinator, \
             patch.object(service, 'read_runtime_budget', AsyncMock(return_value=live)):
            coordinator.return_value.inspect = AsyncMock(return_value={'blocked': False})
            state = await instance.read_state('test-run')
        self.assertEqual(state['research']['node_attempts'], {'plan': 1})
        self.assertEqual(state['runtime_budget']['node_attempts']['research'], 1)
        state['draft'] = state['research']
        counts = {'queries': 7, 'sources': 8, 'facts': 47, 'references': 0}
        self.assertEqual(pending_progress(state, {'node': 'research', 'attempt': 1,
            'progress': counts})['counts'], counts)
