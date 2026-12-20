import assert from 'node:assert/strict'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'
const { applyTaskEvent, emptyResearch, reportProjection } = await importResearchModule('研究过程状态.ts')

test('工作台与过程共用章节内容，保存后正式报告覆盖，切版本各自独立', () => {
  const headings = ['一', '二'].map((title, i) => ({ section_id: String(i + 1), index: i + 1, title }))
  const active = [
    event(1, 'item_started', 'stage', 'write', 'task:t', { sections: headings }),
    event(2, 'item_started', 'section', 'second', 'write', headings[1]),
    event(3, 'content_delta', 'section', 'second', 'write', { text: '研究中正文' }),
  ].reduce(applyTaskEvent, emptyResearch('t'))
  const chapters = reportProjection(active).chapters
  assert.deepEqual(chapters.map(entry => entry.heading.title), ['一', '二'])
  assert.equal(chapters[1].current.text, '研究中正文')
  assert.equal(reportProjection(emptyResearch('history'), '历史消息').report, '历史消息')
  const delivered = applyTaskEvent(active, event(4, 'task_completed', 'task', 'task:t', null, { final_report: '正式报告' }))
  assert.equal(reportProjection(delivered, '晚到的检查点草稿').report, '正式报告')
  assert.equal(reportProjection(active).report, '')
})
