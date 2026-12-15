import assert from 'node:assert/strict'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'

test('资料读取的 502 仍拒绝请求，同样的会话详情错误仍走全局提示', async t => {
  const { outputFiles } = await build({
    stdin: {
      contents: `export { getResearchBundle, getSession } from './session'
        export { request } from './request'`,
      resolveDir: fileURLToPath(new URL('../src/api/', import.meta.url)),
    },
    bundle: true, write: false, format: 'esm', platform: 'browser',
    plugins: [{ name: '登录状态替身', setup(builder) {
      builder.onResolve({ filter: /^@\/store\/auth$/ }, () => ({ path: '登录', namespace: '测试' }))
      builder.onLoad({ filter: /.*/, namespace: '测试' }, () => ({
        contents: 'export const authActions = { getGeneration: () => 0 }',
      }))
    } }],
  })
  const { getResearchBundle, getSession, request } = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text).toString('base64')}`)
  const messages = []
  globalThis.window = { $app: { message: { error: message => messages.push(message) } } }
  t.after(() => { delete globalThis.window })
  const paths = []
  const message = 'Request failed with status code 502'
  request.defaults.adapter = async config => {
    paths.push(config.url)
    throw Object.assign(new Error(message), { response: { config, status: 502, data: { detail: '替身 502' } } })
  }

  const rejectsWith502 = error => error.response?.status === 502
  await assert.rejects(() => getResearchBundle('session', 'task'), rejectsWith502)
  assert.deepEqual(messages, [])
  await assert.rejects(() => getSession('session'), rejectsWith502)
  assert.deepEqual(messages, [message])
  assert.deepEqual(paths, ['/sessions/session/tasks/task/research-state', '/sessions/session'])
})
