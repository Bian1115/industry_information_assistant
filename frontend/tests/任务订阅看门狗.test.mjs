import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import ts from 'typescript'

// 替身 EventSource：记录创建的连接，由测试手动触发事件。
const sources = []
class FakeEventSource {
  static CONNECTING = 0
  static OPEN = 1
  static CLOSED = 2
  constructor(url) {
    this.url = url
    this.readyState = 0
    this.listeners = {}
    this.closed = false
    sources.push(this)
  }
  addEventListener(type, fn) { this.listeners[type] = fn }
  close() { this.closed = true; this.readyState = 2 }
  emit(seq, event_type = 'content_delta') {
    this.onmessage({ data: JSON.stringify({ task_id: 't', seq, event_type, payload: {} }) })
  }
  heartbeat() { this.listeners.heartbeat?.({ data: '' }) }
}
globalThis.EventSource = FakeEventSource

const compile = source => ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 } }).outputText
const source = compile(await readFile(new URL('../src/pages/chat/任务订阅.ts', import.meta.url), 'utf8'))
  .replace(/import \{ taskStreamUrl \} from ['"]@\/api\/session['"];?/,
    'const taskStreamUrl = (s, t, a = 0) => `/api/sessions/${s}/tasks/${t}/stream?after_seq=${a}`;')
const { subscribeTask } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)

test('45 秒没有任何消息时提示重连，并从最后序号重新订阅', t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] })
  sources.length = 0
  const states = []
  const events = []
  const sub = subscribeTask({ sessionId: 's', taskId: 't', onEvent: e => { events.push(e.seq) }, onConnection: s => states.push(s) })
  const first = sources[0]
  first.onopen()
  first.emit(1)
  first.emit(2)
  // 心跳持续到达时不重连
  t.mock.timers.tick(40000)
  first.heartbeat()
  t.mock.timers.tick(40000)
  assert.equal(sources.length, 1)
  // 完全静默 45 秒：关闭旧连接，带最后序号重连
  t.mock.timers.tick(45000)
  assert.equal(sources.length, 2)
  assert.ok(first.closed)
  assert.match(sources[1].url, /after_seq=2$/)
  assert.equal(states.at(-1), 'reconnecting')
  // 旧连接迟到的消息被忽略；新连接正常接收并恢复“已连接”
  first.emit(3)
  sources[1].onopen()
  sources[1].emit(3)
  assert.equal(states.at(-1), 'connected')
  assert.equal(sub.lastSeq(), 3)
  sub.close()
  t.mock.timers.tick(100000)
  assert.equal(sources.length, 2)
})

test('收到终态事件后看门狗停止', t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] })
  sources.length = 0
  const ends = []
  subscribeTask({ sessionId: 's', taskId: 't', onEvent: () => {}, onEnd: r => ends.push(r) })
  sources[0].onopen()
  sources[0].emit(1, 'task_completed')
  t.mock.timers.tick(200000)
  assert.equal(sources.length, 1)
  assert.ok(sources[0].closed)
})
