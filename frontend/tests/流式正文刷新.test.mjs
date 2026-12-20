import assert from 'node:assert/strict'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'

const { createMarkdownRefresh } = await importResearchModule('component/研究过程/流式正文调度.ts')
const { applyTaskEvent, currentChapters, emptyResearch, reportProjection } = await importResearchModule('研究过程状态.ts')

test('章节每 50 毫秒收到片段，两侧在输出期间持续刷新并立即展示采纳正文', t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 0 })
  const left = []
  const right = []
  const leftRefresh = createMarkdownRefresh('', value => left.push({ time: Date.now(), value }), Date.now)
  const rightRefresh = createMarkdownRefresh('', value => right.push({ time: Date.now(), value }), Date.now)
  const heading = { section_id: '一', index: 1, title: '第一章' }
  let state = applyTaskEvent(emptyResearch('t'), event(1, 'item_started', 'stage', '写作', null, { sections: [heading] }))
  state = applyTaskEvent(state, event(2, 'item_started', 'section', '章节', '写作', heading))

  function updatePanels(expected, streaming) {
    const leftChapter = currentChapters(state)[0].items.at(-1)
    const rightChapter = reportProjection(state).chapters[0].current
    assert.equal(leftChapter, rightChapter)
    assert.equal(leftChapter.status, 'running')
    assert.equal(leftChapter.text, expected)
    for (const [chapter, refresh] of [[leftChapter, leftRefresh], [rightChapter, rightRefresh]]) {
      const writing = chapter.status === 'running' && !chapter.outputComplete
      assert.equal(writing, streaming)
      refresh.update(chapter.text, writing)
    }
  }

  updatePanels('', true)
  let body = ''
  for (let i = 1; i <= 40; i++) {
    t.mock.timers.tick(50)
    const text = `第${i}段。\n\n`
    body += text
    state = applyTaskEvent(state, event(i + 2, 'content_delta', 'section', '章节', '写作', { text }))
    updatePanels(body, true)
  }

  assert.deepEqual(left, right)
  assert.ok(left.length >= 8, `2 秒内只刷新了 ${left.length} 次`)
  assert.ok(left[0].time <= 250)
  assert.ok(left.at(-1).time >= 1800)
  for (let i = 1; i < left.length; i++) {
    assert.ok(left[i].time - left[i - 1].time >= 200)
    assert.ok(left[i].value.length > left[i - 1].value.length)
  }
  assert.ok(left.at(-1).value.length < body.length)
  t.diagnostic(`采纳前两侧各刷新 ${left.length} 次（毫秒）${left.map(({ time }) => time).join('、')}`)

  const content = '# 已采纳正文\n\n' + body
  state = applyTaskEvent(state, event(43, 'content_completed', 'section', '章节', '写作', { content }))
  updatePanels(content, false)
  assert.deepEqual(left.at(-1), { time: 2000, value: content })
  assert.deepEqual(right, left)
  const count = left.length
  t.mock.timers.tick(400)
  assert.equal(left.length, count)
  assert.deepEqual(right, left)
})

test('组件卸载时取消排队的正文刷新', t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 0 })
  const publish = t.mock.fn()
  const refresh = createMarkdownRefresh('', publish, Date.now)
  refresh.update('仍在等待显示的正文', true)
  refresh.stop()
  t.mock.timers.tick(200)
  assert.equal(publish.mock.callCount(), 0)
})
