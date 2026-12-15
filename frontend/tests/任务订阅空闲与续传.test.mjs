import assert from 'node:assert/strict'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'
const { subscribeTask } = await importResearchModule('任务订阅.ts')

function fixture(t, options = {}) {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] })
  const events = [], ends = [], statuses = [], sources = [], probes = []
  class Source {
    static CLOSED = 2
    constructor(url) { this.url = url; sources.push(this) }
    addEventListener(_, heartbeat) { this.heartbeat = heartbeat }
    close() { this.readyState = Source.CLOSED; this.closed = true }
    emit(seq, type = 'content_delta') {
      this.onmessage({ data: JSON.stringify(event(seq, type, 'task', 'task:t', null)) })
    }
    fail() { this.readyState = Source.CLOSED; this.onerror() }
  }
  t.mock.method(globalThis, 'fetch', async (_, { signal }) => {
    probes.push(signal)
    if (options.fetch) return options.fetch(signal)
    return { status: options.status || 502, ok: options.status === 200, json: async () => options.task }
  })
  const previous = globalThis.EventSource
  globalThis.EventSource = Source
  t.after(() => { globalThis.EventSource = previous })
  const request = extra => subscribeTask({
    sessionId: 's', taskId: 't', onEvent: e => { events.push(e.seq) },
    onEnd: reason => ends.push(reason), onConnection: status => statuses.push(status), ...extra,
  })
  return { sources, events, ends, statuses, probes, request }
}
const turn = () => new Promise(resolve => setImmediate(resolve))

test('300 秒静默到期独立于打开、看门狗、持续 5xx，且手动重连沿用游标', async t => {
  const f = fixture(t)
  f.request()
  f.sources[0].emit(1)
  for (let elapsed = 0; elapsed < 300; elapsed += 3) {
    f.sources.at(-1).onopen()
    f.sources.at(-1).fail()
    await turn()
    t.mock.timers.tick(3000)
  }
  await turn()
  assert.deepEqual(f.ends, ['idle'])
  assert.equal(f.probes.length, 100)
  assert.match(f.sources.at(-1).url, /after_seq=1$/)
  const count = f.sources.length
  t.mock.timers.tick(450000)
  assert.equal(f.sources.length, count)
  f.request({ afterSeq: 1 })
  f.sources.at(-1).emit(2, 'task_completed')
  await turn()
  assert.deepEqual(f.events, [1, 2])
  assert.deepEqual(f.ends, ['idle', 'terminal'])
})

test('15 秒具名心跳维持 10 分钟，休眠超过截止时间时首个回调即断开', async t => {
  const f = fixture(t)
  f.request()
  for (let elapsed = 0; elapsed < 600; elapsed += 15) {
    t.mock.timers.tick(15000)
    f.sources[0].heartbeat()
  }
  assert.equal(f.sources.length, 1)
  t.mock.timers.setTime(Date.now() + 300001)
  f.sources[0].onopen()
  f.sources[0].emit(1)
  await turn()
  assert.deepEqual(f.ends, ['idle'])
  assert.deepEqual(f.events, [])
})

test('跳号重新订阅、重叠丢弃，终态后清理', async t => {
  const f = fixture(t)
  f.request()
  f.sources[0].emit(1)
  f.sources[0].emit(3)
  assert.match(f.sources[1].url, /after_seq=1$/)
  f.sources[0].emit(2)
  f.sources[1].emit(1)
  f.sources[1].emit(2)
  f.sources[1].emit(3, 'task_completed')
  t.mock.timers.tick(500000)
  await turn()
  assert.deepEqual(f.events, [1, 2, 3])
  assert.deepEqual(f.ends, ['terminal'])
  assert.equal(f.sources.length, 2)
})

for (const [status, reason] of [[401, 'login'], [403, 'unavailable'], [404, 'unavailable'], [200, 'terminal']]) {
  test(`状态探测 ${status} 正常结束并清理计时器`, async t => {
    const f = fixture(t, { status, task: { status: 'completed', last_seq: 9 } })
    f.request({ afterSeq: 9 })
    f.sources[0].fail()
    await turn()
    t.mock.timers.tick(450000)
    assert.deepEqual(f.ends, [reason])
    assert.equal(f.sources.length, 1)
    assert.equal(f.probes[0].aborted, true)
  })
}

test('手动关闭会中止未完成的状态探测', async t => {
  const f = fixture(t, { fetch: () => new Promise(() => {}) })
  const subscription = f.request()
  f.sources[0].fail()
  subscription.close()
  t.mock.timers.tick(400000)
  await turn()
  assert.equal(f.probes[0].aborted, true)
  assert.deepEqual(f.ends, ['closed'])
  assert.equal(f.sources.length, 1)
})

test('完整订阅和中途断开再重叠补发得到相同的报告投影', async t => {
  const f = fixture(t, { status: 502 })
  const { applyTaskEvent, emptyResearch } = await importResearchModule('研究过程状态.ts')
  const start = event(1, 'item_started', 'stage', 'write', 'task:t')
  const part = event(2, 'content_delta', 'section', 'chapter', 'write', { text: '候选正文' })
  const result = event(3, 'content_completed', 'section', 'chapter', 'write', { content: '采纳正文' })
  const done = event(4, 'task_completed', 'task', 'task:t', null, { final_report: '正式报告' })
  const send = (source, ...rows) => rows.forEach(row => source.onmessage({ data: JSON.stringify(row) }))
  let full = emptyResearch('t')
  let resumed = emptyResearch('t')
  f.request({ onEvent: row => { full = applyTaskEvent(full, row) } })
  send(f.sources[0], start, part, result, done)
  f.request({ onEvent: row => { resumed = applyTaskEvent(resumed, row) } })
  send(f.sources[1], start, part)
  f.sources[1].fail()
  await turn()
  t.mock.timers.tick(3000)
  assert.match(f.sources[2].url, /after_seq=2$/)
  send(f.sources[2], part, result, done)
  await turn()
  assert.deepEqual(resumed, full)
})
