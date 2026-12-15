import assert from 'node:assert/strict'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'
const { applyTaskEvent, emptyResearch, roundExpanded, visibleEvidence } = await importResearchModule('研究过程状态.ts')
const { readFold, writeFold } = await importResearchModule('component/研究过程/折叠记录.ts')

test('默认前 2 条，可调整条数，正在输出的证据始终显示', () => {
  const items = ['completed', 'failed', 'completed', 'running'].map((status, id) => ({ id, status }))
  assert.deepEqual(visibleEvidence(items, 2, false).map(item => item.id), [0, 1, 3])
  assert.deepEqual(visibleEvidence(items, 1, false).map(item => item.id), [0, 3])
  assert.equal(visibleEvidence(items, 2, true).length, 4)
})

test('轮次完成后仍展开，下一阶段开始再折叠', () => {
  const rows = [event(1, 'item_started', 'stage', 'research', 'task:t'),
    event(2, 'item_started', 'round', 'round1', 'research'),
    event(3, 'item_completed', 'round', 'round1', 'research', { stats: { pages_read: 2, evidence_saved: 3 } })]
  const state = rows.reduce(applyTaskEvent, emptyResearch('t'))
  assert.equal(roundExpanded(state, state.items.round1), true)
  const next = applyTaskEvent(state, event(4, 'item_started', 'stage', 'review', 'task:t'))
  assert.equal(roundExpanded(next, next.items.round1), false)
  assert.equal(roundExpanded(state, state.items.round1), true)
})

test('任务和对象共同定位折叠记录，浏览器禁用存储时恢复事件默认值', () => {
  const stored = new Map()
  globalThis.localStorage = { getItem: key => stored.get(key), setItem: (key, value) => stored.set(key, value) }
  writeFold('t', 'page', true)
  writeFold('u', 'page', false)
  assert.equal(readFold('t', 'page'), true)
  assert.equal(readFold('u', 'page'), false)
  globalThis.localStorage = { getItem() { throw new Error('disabled') }, setItem() { throw new Error('disabled') } }
  assert.equal(readFold('t', 'page'), undefined)
  assert.doesNotThrow(() => writeFold('t', 'page', false))
})
