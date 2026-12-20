/* Claude 在本机使用。替身服务只读样例和构建目录，采样连接到独立 Chrome。 */
const { createServer } = require('node:http')
const { readFileSync, writeFileSync, mkdirSync } = require('node:fs')
const { join, resolve, extname, sep } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')

const [, , mode, value, output] = process.argv
const sessionId = '替身会话'
const samples = () => JSON.parse(readFileSync(join(__dirname, '../tests/数据/研究事件样例-替身模型.json')))
const json = (res, body, status = 200) => res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body))
const pagePath = '/chat/' + encodeURIComponent(sessionId)
const user = { id: '替身用户', username: '替身用户', email: 'fixture@example.invalid', is_active: true }
const session = { id: sessionId, title: '替身研究会话', session_type: 'deepsearch', message_count: 0 }
const types = { '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2', '.png': 'image/png', '.html': 'text/html; charset=utf-8' }

function serve(port) {
  const fixture = samples()
  const dist = resolve(__dirname, '../dist')
  const initial = process.env.STEP5_CASE || '正常'
  const historyTask = '替身用户编辑'
  const activeTask = initial === '取消' ? '替身接管取消' : initial === '失败' ? '替身任务失败'
    : initial === '旧任务' ? '替身旧任务' : '替身完整研究'
  let status = ['历史', '旧任务'].includes(initial) ? 'completed' : 'running'
  let cancelled = false
  let submitted = false
  let reads = 0
  const rowsFor = taskId => fixture[taskId] || [fixture.替身完整研究.at(-1)]
  const saved = task => rowsFor(task).at(-1).payload.final_report || ''
  const row = (role, task, taskStatus, content, turn) => ({
    id: role + turn, session_id: sessionId, role, content, task_id: task, turn_id: turn,
    task_type: 'research', task_status: taskStatus, created_at: new Date().toISOString(),
  })

  createServer(async (req, res) => {
    const url = new URL(req.url, 'http://localhost')
    const path = decodeURIComponent(url.pathname)
    if (path === '/api/auth/me') return json(res, user)
    if (path === '/api/sessions') return json(res, [session])
    if (path === '/api/sessions/' + sessionId) {
      const messages = [row('user', historyTask, 'completed', '上一轮替身问题', '1'),
        row('assistant', historyTask, 'completed', saved(historyTask), '1')]
      if (initial !== '新研究' || submitted) messages.push(row('user', activeTask, status, '本轮替身问题', '2'))
      if (status === 'completed') messages.push(row('assistant', activeTask, status, saved(activeTask), '2'))
      return json(res, { ...session, messages })
    }
    if (path === '/api/sessions/' + sessionId + '/tasks' && req.method === 'POST') {
      submitted = true
      return json(res, { kind: 'task', task_id: activeTask, status, created: true }, 202)
    }
    const match = path.match(/^\/api\/sessions\/[^/]+\/tasks\/([^/]+)(\/.*)?$/)
    if (match) {
      const [, task, route] = match
      const history = task === historyTask
      const historyRows = rowsFor(task)
      const current = history ? 'completed' : status
      if (route === '/cancel') {
        cancelled = true
        return json(res, { status, task_id: task })
      }
      if (route === '/research-state') {
        if (!history && initial === '资料失败' && ++reads <= 4) return json(res, { detail: '替身 502' }, 502)
        return json(res, { state: { run_id: task, exists: true, status: current, phase: current,
          final_report: current === 'completed' ? saved(task) : '', draft: { raw_sources: [], facts: [] } } })
      }
      if (route === '/stream') {
        if (!history && ['401', '403', '404'].includes(initial)) return json(res, {}, Number(initial))
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' })
        res.write('retry: 3000\n\n')
        const cursor = Number(req.headers['last-event-id'] || url.searchParams.get('after_seq') || 0)
        let closed = false
        let heartbeat
        res.on('close', () => { closed = true; clearInterval(heartbeat) })
        if (!history && ['静默', '心跳'].includes(initial)) {
          if (initial === '心跳') heartbeat = setInterval(() => res.write('event: heartbeat\ndata: {}\n\n'), 15000)
          return
        }
        const ended = current === 'completed'
        for (const [index, original] of historyRows.entries()) {
          const seq = index + 1
          if (seq <= cursor || closed) continue
          const event = { ...original, seq, task_id: task }
          if (cancelled && !history) {
            event.event_type = 'task_failed'
            event.item_type = 'task'
            event.item_id = 'task:' + task
            event.parent_item_id = null
            event.payload = { error_code: 'cancelled', reason: '已取消', task_attempt: 1 }
          }
          res.write(`id: ${seq}\ndata: ${JSON.stringify(event)}\n\n`)
          if (!history && event.event_type === 'task_completed') status = 'completed'
          if (!history && event.event_type === 'task_failed') status = event.payload.error_code === 'cancelled' ? 'cancelled' : 'failed'
          if (cancelled && !history) break
          if (!ended) await delay(200)
        }
        return res.end()
      }
      if (!route) {
        if (!history && ['401', '403', '404'].includes(initial)) return json(res, {}, Number(initial))
        return json(res, { task_id: task, status: current, last_seq: historyRows.length, task_type: 'research' })
      }
    }
    if (path.startsWith('/api/')) return json(res, [])
    const file = resolve(dist, '.' + path)
    if (file.startsWith(dist + sep) && extname(file) && types[extname(file)]) {
      try { return res.writeHead(200, { 'Content-Type': types[extname(file)] }).end(readFileSync(file)) }
      catch { return res.writeHead(404).end() }
    }
    return res.writeHead(200, { 'Content-Type': types['.html'] }).end(readFileSync(join(dist, 'index.html')))
  }).listen(port, '127.0.0.1', () => console.log(`替身会话 http://127.0.0.1:${port}${pagePath}`))
}

async function record(base, directory) {
  if (!directory) throw new Error('采样需要指定结果目录')
  const { chromium } = require(process.env.STEP5_PLAYWRIGHT || 'playwright')
  const browser = await chromium.launch({ channel: 'chrome', headless: false })
  const context = await browser.newContext()
  await context.exposeBinding('step5Record', (_, row) => records.push(row))
  const records = []
  await context.addInitScript(() => {
    const Native = window.EventSource
    window.EventSource = class extends Native {
      constructor(url, options) {
        super(url, options)
        const record = detail => window.step5Record({ time: Date.now(), url, ...detail })
        record({ type: '订阅请求' })
        this.addEventListener('heartbeat', () => record({ type: '心跳' }))
        this.addEventListener('message', message => {
          const event = JSON.parse(message.data)
          record({ type: event.event_type, task: event.task_id, seq: event.seq, item: event.item_id,
            kind: event.item_type, textLength: (event.payload.text || event.payload.content || '').length,
            hasQuote: Array.isArray(event.payload.quotes), references: event.payload.references?.length })
        })
      }
    }
  })
  const page = await context.newPage()
  page.on('request', request => {
    if (request.url().includes('/research-state')) records.push({ time: Date.now(), type: '工作台读取', url: request.url() })
  })
  const destination = resolve(directory)
  mkdirSync(destination, { recursive: true })
  let ticks = 0
  const timer = setInterval(async () => {
    try {
      const content = await page.locator('[data-research-task]').evaluateAll(elements => elements.map(element => ({
        task: element.getAttribute('data-research-task'), seq: element.getAttribute('data-last-seq'),
        items: Array.from(element.querySelectorAll('[data-item-id]'), item => ({
          id: item.getAttribute('data-item-id'), status: item.getAttribute('data-item-status'),
          textLength: item.textContent.length, hasQuote: Boolean(item.querySelector('blockquote')),
        })),
      })))
      records.push({ time: Date.now(), type: '页面快照', content })
      if (++ticks % 10 === 0) writeFileSync(join(destination, '页面采样.json'), JSON.stringify(records, null, 2))
    } catch { /* 页面切换期间下一次采样会继续。 */ }
  }, 500)
  await page.goto(base)
  console.log('在 Chrome 中执行验收步骤。回到终端按 Enter 保存采样和当前截图。')
  process.stdin.resume()
  try {
    await new Promise(done => { process.stdin.once('data', done); page.once('close', done) })
    if (!page.isClosed()) await page.screenshot({ path: join(destination, '页面截图.png'), fullPage: true })
  } finally {
    clearInterval(timer)
    writeFileSync(join(destination, '页面采样.json'), JSON.stringify(records, null, 2))
    await browser.close()
    process.stdin.pause()
  }
}

if (mode === '--替身') serve(Number(value || 5187))
else if (mode === '--采样' && value) record(value, output).catch(error => {
  console.error(error)
  process.exitCode = 1
})
else console.log('用法：node scripts/流式步骤5页面验收.cjs --替身 [端口] 或 --采样 页面网址 输出目录')
