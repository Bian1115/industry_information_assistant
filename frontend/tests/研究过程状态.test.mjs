import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'

const stateModule = await importResearchModule('研究过程状态.ts')
const { applyTaskEvent, childrenOf, currentChapters, emptyResearch, evidenceWarning, roundStats } = stateModule
const { createResearchStore } = await importResearchModule('研究过程仓库.ts')
const samples = JSON.parse(await readFile(new URL('数据/研究事件样例-替身模型.json', import.meta.url)))
const reduce = (events, taskId = events[0].task_id) => events.reduce(applyTaskEvent, emptyResearch(taskId))

test('接管后在写作阶段展示续跑提示并接收补写章节，刷新重放结果相同', () => {
  const chapter = { section_id: 'sec_1', index: 1, title: '第一章' }
  const message = '从断点继续：已复用 1 次模型调用、0 次工具调用'
  const rows = [
    event(1, 'item_started', 'task', 'task:t', null, { task_attempt: 1 }),
    event(2, 'item_started', 'stage', 'write', 'task:t', { task_attempt: 1, title: '写作', sections: [chapter] }),
    event(3, 'item_started', 'section', 'chapter', 'write', { ...chapter, task_attempt: 1 }),
    event(4, 'content_delta', 'section', 'chapter', 'write', { task_attempt: 1, text: '首轮的部分正文' }),
    event(5, 'item_started', 'task', 'task:t', null, { task_attempt: 2, resumed: true }),
    event(6, 'item_completed', 'notice', 'resumed_from_checkpoint:2', 'write',
      { task_attempt: 2, message, reused_llm_calls: 1, reused_tool_calls: 0 }),
    event(7, 'content_completed', 'section', 'chapter', 'write', { ...chapter, task_attempt: 2, content: '回放的完整正文' }),
    event(8, 'item_completed', 'section', 'chapter', 'write', { ...chapter, task_attempt: 2 }),
    event(9, 'item_completed', 'stage', 'write', 'task:t', { task_attempt: 2 }),
    event(10, 'task_completed', 'task', 'task:t', null, { task_attempt: 2 }),
  ]
  let publish
  const store = createResearchStore(callback => { publish = callback; return 1 })
  rows.slice(0, 5).forEach(store.apply)
  publish()
  assert.equal(store.read('t').items.write.status, 'interrupted')

  store.apply(rows[5])
  publish()
  const resumed = store.read('t')
  assert.equal(resumed.items.write.status, 'running')
  assert.equal(resumed.currentStage, 'write')
  assert.equal(resumed.resumed, true)
  const notice = childrenOf(resumed, 'write').find(item => item.kind === 'notice')
  assert.equal(notice.status, 'completed')
  assert.equal(notice.payload.message, message)
  assert.equal(resumed.items.chapter.text, '首轮的部分正文')

  rows.slice(6).forEach(store.apply)
  publish()
  const finished = store.read('t')
  assert.equal(finished.items.write.status, 'completed')
  assert.equal(currentChapters(finished)[0].current.status, 'completed')
  assert.equal(currentChapters(finished)[0].current.text, '回放的完整正文')
  assert.deepEqual(reduce(rows), finished)
})

const writtenChapter = (status) => [
  event(1, 'item_started', 'stage', 'write', 'task:t', { task_attempt: 1 }),
  event(2, 'item_started', 'section', 'chapter', 'write', { task_attempt: 1, section_id: 's1' }),
  event(3, 'content_delta', 'section', 'chapter', 'write', { task_attempt: 1, text: '旧模型正文' }),
  ...(status === 'interrupted' ? [] : [
    event(4, status === 'failed' ? 'item_failed' : 'item_completed', 'section', 'chapter', 'write',
      { task_attempt: 1, content: '旧模型正文' }),
  ]),
]

for (const status of ['completed', 'interrupted', 'failed']) {
  for (const type of ['item_started', 'content_delta']) {
    test(`${status} 的章节收到新执行的 ${type} 后从空正文重新生成并完成`, () => {
      const before = reduce([
        ...writtenChapter(status),
        event(5, 'item_started', 'task', 'task:t', null, { task_attempt: 2, resumed: true }),
      ])
      assert.equal(before.items.chapter.status, status)
      const after = applyTaskEvent(before, event(6, type, 'section', 'chapter', 'write',
        { task_attempt: 2, text: '新模型正文' }))
      assert.equal(after.items.chapter.status, 'running')
      assert.equal(after.items.chapter.text, type === 'content_delta' ? '新模型正文' : '')
      assert.equal(after.items.chapter.outputComplete, undefined)
      assert.equal(after.items.write.status, 'running')

      const continued = applyTaskEvent(after, event(7, 'content_delta', 'section', 'chapter', 'write',
        { task_attempt: 2, text: '后续片段' }))
      assert.equal(continued.items.chapter.text, type === 'content_delta' ? '新模型正文后续片段' : '后续片段')
      const complete = [
        event(8, 'item_completed', 'section', 'chapter', 'write', { task_attempt: 2, content: '新模型正文与结尾' }),
        event(9, 'item_completed', 'stage', 'write', 'task:t', { task_attempt: 2 }),
      ].reduce(applyTaskEvent, continued)
      assert.equal(complete.items.chapter.status, 'completed')
      assert.equal(complete.items.chapter.text, '新模型正文与结尾')
    })
  }
}

test('回放命中的已完成章节保留原文和完成状态', () => {
  // 账本跳过更早执行已提交的回放事件，回放入口也不会发布正文增量。
  const resumed = reduce([
    ...writtenChapter('completed'),
    event(5, 'item_started', 'task', 'task:t', null, { task_attempt: 2, resumed: true }),
    event(6, 'item_completed', 'notice', 'resumed_from_checkpoint:2', 'write',
      { task_attempt: 2, reused_llm_calls: 1, reused_tool_calls: 0 }),
    event(7, 'item_completed', 'stage', 'write', 'task:t', { task_attempt: 2 }),
  ])
  assert.equal(resumed.items.chapter.status, 'completed')
  assert.equal(resumed.items.chapter.text, '旧模型正文')
  assert.equal(resumed.items.chapter.taskAttempt, 1)
})

for (const content of ['新证据正文', '旧证据正文']) {
  test(`重抽证据收到实时增量和本次完成事件后显示为已完成（${content}）`, () => {
    const running = reduce([
      event(1, 'item_started', 'stage', 'search', 'task:t', { task_attempt: 1 }),
      event(2, 'item_started', 'evidence', 'fact', 'search', { task_attempt: 1 }),
      event(3, 'content_delta', 'evidence', 'fact', 'search', { task_attempt: 1, text: '旧证据正文' }),
      event(4, 'content_completed', 'evidence', 'fact', 'search',
        { task_attempt: 1, evidence_id: 'e1', content: '旧证据正文' }),
      event(5, 'content_delta', 'evidence', 'fact', 'search', { task_attempt: 2, text: content }),
    ])
    assert.equal(running.items.fact.status, 'running')
    assert.equal(running.items.fact.text, content)
    const completed = applyTaskEvent(running, event(6, 'content_completed', 'evidence', 'fact', 'search',
      { task_attempt: 2, evidence_id: 'e1', content }))
    assert.equal(completed.items.fact.status, 'completed')
    assert.equal(completed.items.fact.text, content)
    assert.equal(completed.items.fact.taskAttempt, 2)
    assert.equal(completed.counts.facts, 1)
  })
}

for (const kind of ['stage', 'evidence']) {
  test(`失败阶段收到新执行的 ${kind} 事件后从进行中转为完成`, () => {
    const previous = reduce([
      event(1, 'item_started', 'stage', 'search', 'task:t', { task_attempt: 1 }),
      event(2, 'item_started', 'webpage', 'page', 'search', { task_attempt: 1 }),
      event(3, 'item_failed', 'stage', 'search', 'task:t', { task_attempt: 1, reason: '上次失败' }),
      event(4, 'item_completed', 'evidence', 'saved', 'page', { task_attempt: 1 }),
      event(5, 'item_started', 'task', 'task:t', null, { task_attempt: 2, resumed: true }),
    ])
    assert.equal(previous.items.search.status, 'failed')
    const resumed = applyTaskEvent(previous, kind === 'stage'
      ? event(6, 'retrying', 'stage', 'search', 'task:t', { task_attempt: 2, attempt: 2 })
      : event(6, 'item_completed', 'evidence', 'added', 'page', { task_attempt: 2 }))
    assert.equal(resumed.items.search.status, 'running')
    assert.equal(resumed.items.search.taskAttempt, 2)
    assert.equal(resumed.items.saved.status, 'completed')
    const completed = applyTaskEvent(resumed, event(7, 'item_completed', 'stage', 'search', 'task:t', { task_attempt: 2 }))
    assert.equal(completed.items.search.status, 'completed')
  })
}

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
