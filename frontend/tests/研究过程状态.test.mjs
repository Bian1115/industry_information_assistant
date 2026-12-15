import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'

const stateModule = await importResearchModule('研究过程状态.ts')
const { applyTaskEvent, childrenOf, currentChapters, emptyResearch, evidenceWarning, roundStats } = stateModule
const { createResearchStore } = await importResearchModule('研究过程仓库.ts')
const samples = JSON.parse(await readFile(new URL('数据/研究事件样例-替身模型.json', import.meta.url)))
const reduce = (events, taskId = events[0].task_id) => events.reduce(applyTaskEvent, emptyResearch(taskId))

test('父对象晚到且同级交错时按大纲序号排序，无序号按首个事件排序', () => {
  const state = reduce([
    event(1, 'item_started', 'plan_section', 'b', 'parent', { index: 2 }),
    event(2, 'item_started', 'plan_section', 'c', 'parent'),
    event(3, 'content_delta', 'plan_section', 'b', 'parent', { text: '第二章' }),
    event(4, 'item_started', 'plan_section', 'a', 'parent', { index: 1 }),
    event(5, 'item_started', 'plan', 'parent', 'task:t', { title: '研究计划' }),
    event(6, 'item_started', 'plan_section', 'd', 'parent'),
  ])
  assert.equal(state.lastSeq, 6)
  assert.equal(state.items.parent.payload.title, '研究计划')
  assert.deepEqual(childrenOf(state, 'parent').map(item => item.id), ['a', 'b', 'c', 'd'])
  assert.equal(state.items.b.text, '第二章')
})

test('完整替身链路逐对象展示，采纳正文替换增量且章节保存事件才标记完成', () => {
  const rows = samples.替身完整研究
  const accepted = rows.find(e => e.event_type === 'content_completed' && e.item_type === 'section')
  const before = reduce(rows.slice(0, accepted.seq - 1))
  assert.match(before.items[accepted.item_id].text, /unknown.invalid/)
  const after = applyTaskEvent(before, accepted)
  assert.equal(after.items[accepted.item_id].text, accepted.payload.content)
  assert.equal(after.items[accepted.item_id].status, 'running')
  const state = reduce(rows)
  assert.equal(state.items[accepted.item_id].status, 'completed')
  assert.equal(state.lastSeq, rows.at(-1).seq)
  assert.equal(state.finalReport, rows.at(-1).payload.final_report)
  assert.deepEqual(state.references, rows.at(-1).payload.references)
  assert.equal(currentChapters(state).length, 3)
  assert.equal(state.items[rows.find(e => e.item_type === 'review').item_id].payload.quality_score, 80)
  const round = Object.values(state.items).find(item => item.kind === 'round')
  assert.deepEqual(roundStats(state, round), { pagesStarted: 1, pagesRead: 1, evidenceSaved: 1 })
  const evidence = Object.values(state.items).filter(item => item.kind === 'evidence')
  assert.equal(evidence.filter(item => item.payload.quotes?.length).length, 2)
  assert.equal(evidence.filter(item => item.payload.duplicate).length, 1)
  assert.ok(evidence.find(item => item.status === 'failed' && !item.payload.quotes))
})

test('六种证据拒绝及未知代码保留文字，接管和取消将未收口条目标记已中断', () => {
  const state = reduce(samples.替身接管取消)
  assert.equal(state.status, 'cancelled')
  assert.equal(state.resumed, true)
  assert.equal(state.taskAttempt, 2)
  const evidence = Object.values(state.items).filter(item => item.kind === 'evidence')
  const warnings = evidence.map(evidenceWarning)
  for (const reason of ['未找到对应原文', '关联章节无效', '关联要求无效', '来源不在允许的网站范围内', '格式不完整', '未完成']) {
    assert.ok(warnings.includes(`⚠ ${reason} · 该条未用于报告写作`))
  }
  const rejected = evidence.filter(item => item.status === 'failed')
  assert.equal(rejected.length, 6)
  assert.ok(rejected.every(item => item.text && !item.payload.quotes))
  assert.match(evidenceWarning({ ...rejected[0], payload: { reason_code: 'unknown' } }), /未通过校验/)
  assert.equal(evidence.filter(item => item.status === 'interrupted').length, 1)
  assert.equal(reduce(samples.替身任务失败).reason, '替身失败')
})

test('重写保留显式失败块，新的尝试只中断没有收口的块，已保存章节保留', () => {
  const state = reduce(samples.替身完整研究)
  const { items } = currentChapters(state)[0]
  assert.deepEqual(items.map(item => item.status), ['failed', 'completed'])
  assert.notEqual(items[0].id, items[1].id)
  assert.equal(items[0].retry.nextId, items[1].id)
  const chapter = { section_id: 'sec_1', index: 1, title: '一' }
  const resumed = reduce([
    event(1, 'item_started', 'task', 'task:t', null, { task_attempt: 1 }),
    event(2, 'item_started', 'section', 'saved', 'write1', chapter),
    event(3, 'item_completed', 'section', 'saved', 'write1', { content: '保存正文' }),
    event(4, 'item_started', 'section', 'partial', 'write1', { section_id: 'sec_2', index: 2 }),
    event(5, 'content_delta', 'section', 'partial', 'write1', { text: '中断时的文字' }),
    event(6, 'item_started', 'task', 'task:t', null, { resumed: true, task_attempt: 2 }),
    event(7, 'item_started', 'section', 'fresh', 'write2', { section_id: 'sec_2', index: 2, task_attempt: 2 }),
  ])
  assert.equal(resumed.items.saved.status, 'completed')
  assert.equal(resumed.items.partial.status, 'interrupted')
  assert.equal(resumed.items.partial.text, '中断时的文字')
  assert.equal(resumed.items.fresh.status, 'running')
})

test('仓库按任务和帧批量通知，终态立即交付，清理取消排队回调', () => {
  let job, cancelled
  const published = []
  const store = createResearchStore(fn => { job = fn; return 18 }, id => { cancelled = id })
  store.subscribe('t', () => published.push(['t', store.read('t').lastSeq]))
  store.subscribe('u', () => published.push(['u', store.read('u').lastSeq]))
  store.apply(event(1, 'item_started', 'task', 'task:t', null))
  store.apply(event(2, 'item_started', 'stage', 'stage-a', 'task:t'))
  store.apply(event(1, 'item_started', 'task', 'task:u', null, {}, 'u'))
  assert.equal(store.lastSeq('t'), 2)
  assert.deepEqual(published, [])
  job()
  assert.deepEqual(published, [['t', 2], ['u', 1]])
  store.apply(event(3, 'task_completed', 'task', 'task:t', null, { final_report: '最终内容' }))
  assert.equal(store.read('t').finalReport, '最终内容')
  assert.deepEqual(published.at(-1), ['t', 3])
  store.apply(event(2, 'item_started', 'stage', 'stage-a', 'task:u', {}, 'u'))
  store.clear()
  assert.equal(cancelled, 18)
  job()
  assert.equal(store.read('u').lastSeq, 0)
  assert.equal(published.length, 3)
})
