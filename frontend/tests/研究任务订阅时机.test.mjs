import assert from 'node:assert/strict'
import test from 'node:test'
import { importResearchModule } from './研究测试装配.mjs'
const { initialSubscription, activeTask } = await importResearchModule('任务订阅时机.ts')
const item = (runId, type, researchStatus, content = '') => ({ role: 'assistant', runId, type, researchStatus, content })

test('恢复时只主动订阅活动任务和确需失败原因的聊天', () => {
  assert.equal(initialSubscription(item('a', 'deepsearch', 'queued')), 'active')
  assert.equal(initialSubscription(item('a', 'deepsearch', 'running')), 'active')
  assert.equal(initialSubscription(item('a', 'deepsearch', 'completed', '已保存报告')), null)
  assert.equal(initialSubscription(item('a', 'deepsearch', 'failed')), null)
  assert.equal(initialSubscription(item('b', 'normal', 'completed', '已保存回答')), null)
  assert.equal(initialSubscription(item('b', 'normal', 'cancelled')), 'history')
  assert.equal(initialSubscription(item(undefined, 'normal', 'clarification')), null)
})

test('停止只定位活动任务，历史研究、普通无任务消息及工作台切换与它无关', () => {
  const running = item('a', 'deepsearch', 'running')
  const history = item('b', 'deepsearch', 'completed', '报告')
  assert.equal(activeTask([running, history]), running)
  assert.equal(activeTask([running, history, item(undefined, 'normal', 'clarification')]), running)
  assert.equal(activeTask([history]), undefined)
})

test('页面的任务订阅回调只开一条历史连接，依次处理排队项，已缓存项展开不请求', async () => {
  const { readFile } = await import('node:fs/promises')
  const { default: ts } = await import('typescript')
  const { runInNewContext } = await import('node:vm')
  const source = await readFile(new URL('../src/pages/chat/index.tsx', import.meta.url), 'utf8')
  const tree = ts.createSourceFile('index.tsx', source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX)
  let callback
  function visit(node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(tree) === 'connect') {
      callback = node.initializer.arguments[0].getText(tree)
    }
    ts.forEachChild(node, visit)
  }
  visit(tree)
  assert.ok(callback)
  const opened = [], applied = []
  const context = {
    sessionId: 'session', mounted: { current: true },
    subscriptions: { current: new Map() }, historical: { current: new Map() },
    historicalInFlight: { current: null }, recovered: { current: new Set() }, unavailable: { current: new Set() },
    cursors: { current: new Map() }, ChatType: { Deepsearch: 'deepsearch' },
    store: { apply: row => applied.push(row) }, workbench: { current: undefined },
    setNotices() {}, isTerminal: row => row.event_type === 'task_completed',
    subscribeTask(options) { opened.push(options); return { close() {} } },
  }
  const js = ts.transpileModule(`(${callback})`, { compilerOptions: { target: ts.ScriptTarget.ES2020 } }).outputText
  const connect = runInNewContext(js, context)
  const historyA = item('history-a', 'deepsearch', 'completed')
  const historyB = item('history-b', 'deepsearch', 'completed')
  connect(historyA, 'history')
  connect(historyA, 'history')
  connect(historyB, 'history')
  connect(historyB, 'history')
  connect(item('active', 'deepsearch', 'queued'), 'active')
  assert.deepEqual(opened.map(sub => [sub.taskId, sub.afterSeq]), [['history-a', 0], ['active', 0]])
  opened[0].onEvent({ event_type: 'task_completed', seq: 3 })
  opened[0].onEnd('terminal')
  assert.deepEqual(opened.map(sub => sub.taskId), ['history-a', 'active', 'history-b'])
  connect(historyA, 'history')
  assert.equal(opened.length, 3)
  context.mounted.current = false
  opened[1].onEvent({ event_type: 'task_completed', seq: 2 })
  assert.equal(applied.length, 1)
})
