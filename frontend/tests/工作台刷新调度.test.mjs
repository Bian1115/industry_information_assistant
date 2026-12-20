import assert from 'node:assert/strict'
import test from 'node:test'
import { event, importResearchModule } from './研究测试装配.mjs'
const { createWorkbenchRefresh, refreshOnEvent } = await importResearchModule('工作台刷新.ts')
const tick = async (t, ms) => { t.mock.timers.tick(ms); await Promise.resolve() }

test('只在阶段、轮次或终态刷新，与任意对象正文事件无关', () => {
  for (const kind of ['stage', 'round']) {
    assert.equal(refreshOnEvent(event(1, 'item_completed', kind, 'id', 'task:t')), true)
  }
  for (const type of ['task_completed', 'task_failed']) {
    assert.equal(refreshOnEvent(event(1, type, 'task', 'task:t', null)), true)
  }
  assert.equal(refreshOnEvent(event(1, 'item_completed', 'section', 'id', 'task:t')), false)
  assert.equal(refreshOnEvent(event(1, 'content_delta', 'stage', 'id', 'task:t')), false)
})

test('首次立刻读，连续触发满 3 秒执行尾次，切换后丢弃旧请求', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 0 })
  const calls = [], values = []
  let resolve
  const first = createWorkbenchRefresh(() => {
    calls.push(Date.now())
    return calls.length === 1 ? Promise.resolve('旧任务首读') : new Promise(done => { resolve = done })
  }, value => values.push(value), () => assert.fail('unexpected'))
  first.request()
  await tick(t, 100)
  first.request()
  await tick(t, 800)
  first.request()
  await tick(t, 2099)
  assert.equal(calls.length, 1)
  await tick(t, 1)
  assert.equal(calls[1] - calls[0], 3000)
  first.close()
  const next = createWorkbenchRefresh(async () => '新任务资料', value => values.push(value), () => assert.fail('unexpected'))
  next.request()
  resolve('晚到的旧任务资料')
  await tick(t, 0)
  assert.deepEqual(values, ['旧任务首读', '新任务资料'])
})

test('502 后按 2、4、8 秒重试，失败仅通知资料错误，手动读取可恢复', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 0 })
  const calls = [], changes = []
  const refresh = createWorkbenchRefresh(async () => {
    calls.push(Date.now())
    if (calls.length < 5) throw Error('502')
    return '最新资料'
  }, value => changes.push(value), () => changes.push('资料读取失败'))
  refresh.request()
  await tick(t, 0)
  await tick(t, 2000)
  await tick(t, 4000)
  await tick(t, 8000)
  assert.deepEqual(calls.slice(1).map((time, i) => time - calls[i]), [2000, 4000, 8000])
  assert.deepEqual(changes, ['资料读取失败'])
  refresh.request()
  await tick(t, 0)
  assert.deepEqual(changes, ['资料读取失败', '最新资料'])
})
