import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import ts from 'typescript'

const compile = source => ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 } }).outputText
let handler
let calls
globalThis.__researchReadRequest = { get: async (url, config) => { calls.push(url); return handler(url, config) } }
const source = compile(await readFile(new URL('../src/api/session.ts', import.meta.url), 'utf8'))
  .replace(/import \{ request \} from ['"]\.\/request['"];?/, 'const request = globalThis.__researchReadRequest;')
const { getResearchBundle } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)

test('研究工作台资料只读任务下的研究状态接口', async () => {
  for (const exists of [true, false]) {
    calls = []
    handler = async () => ({ data: { state: { pipeline: 'graph', exists, run_status: 'failed', status: 'running', draft: { final_report: '已保存报告' } } } })
    const result = await getResearchBundle('session-1', 'run-1')
    assert.equal(result.run_status, 'failed')
    assert.equal(result.final_report, '已保存报告')
    assert.deepEqual(calls, ['/sessions/session-1/tasks/run-1/research-state'])
  }
})

test('权限及服务器错误不能触发历史降级或被吞掉', async () => {
  for (const status of [401, 403, 404, 500]) {
    calls = []
    const error = { response: { status } }
    handler = async () => { throw error }
    await assert.rejects(getResearchBundle('session-1', 'run-1'), value => value === error)
    assert.equal(calls.length, 1)
  }
})

