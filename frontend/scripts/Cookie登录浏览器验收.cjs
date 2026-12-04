/* 真实构建页面 + 真实 HTTPS Cookie；后端为隔离 SQLite 验收应用，不调用模型。 */
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const { chromium } = require('/Users/bxy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright')
const OUT = path.resolve(process.argv[2])
const WEB = 'https://localhost:18443'
const SA = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
const SB = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'
const TA = 'aaaaaaaa-1111-4111-8111-111111111111'
const TB = 'bbbbbbbb-1111-4111-8111-111111111111'

async function main() {
  const records = [], requests = [], pageErrors = []
  const browser = await chromium.launch({ headless: true, channel: 'chrome' })
  const context = await browser.newContext({ ignoreHTTPSErrors: true, viewport: { width: 1440, height: 960 } })
  const page = await context.newPage()
  page.setDefaultTimeout(15000)
  page.setDefaultNavigationTimeout(15000)
  page.on('pageerror', error => pageErrors.push(error.message))
  page.on('request', request => {
    if (request.url().startsWith(WEB + '/api/')) {
      requests.push({ method: request.method(), path: new URL(request.url()).pathname,
                      authorization_present: !!request.headers()['authorization'] })
    }
  })
  async function check(name, work) {
    try { console.log('验收：' + name); await work(); records.push({ name, passed: true }) }
    catch (error) { records.push({ name, passed: false, error: error.message }); throw error }
  }
  async function login(user) {
    await page.getByPlaceholder('用户名或邮箱').fill(user)
    await page.getByPlaceholder('密码', { exact: true }).fill('Cookie-test-password-2026')
    await page.getByRole('button', { name: /^登\s*录$/ }).click()
    await page.waitForURL('**/chat')
    await page.getByText('研究与对话历史', { exact: true }).click()
  }
  let cookieMetadata = []
  try {
    await check('未登录访问聊天页跳转登录', async () => {
      await page.goto(WEB + '/chat')
      await page.waitForURL('**/login')
      assert.equal((await context.request.get(WEB + '/api/sessions')).status(), 401)
    })
    await check('实际登录页面成功登录并显示本人会话', async () => {
      await login('cookie_user_a')
      await page.getByText('甲的验收会话', { exact: true }).first().waitFor()
      assert.equal(await page.getByText('乙的验收会话', { exact: true }).count(), 0)
    })
    await check('Secure HttpOnly SameSite Cookie实际保存且脚本不可读', async () => {
      const cookies = await context.cookies(WEB)
      const cookie = cookies.find(c => c.name === 'auth_session')
      assert(cookie)
      assert(cookie.httpOnly && cookie.secure)
      assert.equal(cookie.sameSite, 'Lax')
      cookieMetadata = cookies.map(({ value, ...metadata }) => metadata)
      const state = await page.evaluate(() => ({ cookie: document.cookie, localAuth: localStorage.getItem('auth') }))
      assert(!state.cookie.includes('auth_session'))
      assert.equal(state.localAuth, null)
    })
    await check('刷新页面通过Cookie恢复身份和会话列表', async () => {
      await page.reload()
      await page.getByText('研究与对话历史', { exact: true }).click()
      await page.getByText('甲的验收会话', { exact: true }).first().waitFor()
      assert.equal(new URL(page.url()).pathname, '/chat')
    })
    await check('原生EventSource自动携带Cookie通过订阅权限检查', async () => {
      const event = await page.evaluate(({ SA, TA }) => new Promise((resolve, reject) => {
        const source = new EventSource(`/api/sessions/${SA}/tasks/${TA}/stream`)
        const timeout = setTimeout(() => { source.close(); reject(Error('订阅超时')) }, 5000)
        source.addEventListener('authorized', event => {
          clearTimeout(timeout); source.close(); resolve(JSON.parse(event.data))
        })
        source.onerror = () => { clearTimeout(timeout); source.close(); reject(Error('订阅鉴权失败')) }
      }), { SA, TA })
      assert.equal(event.authorized, true)
    })
    await check('拒绝其他用户会话及会话任务错配', async () => {
      for (const url of [`/api/sessions/${SB}`, `/api/sessions/${SB}/tasks/${TB}/stream`, `/api/sessions/${SA}/tasks/${TB}/stream`]) {
        const status = await page.evaluate(async url => (await fetch(url)).status, url)
        assert.equal(status, 404)
      }
    })
    await check('携带真实Cookie的外来源写操作被拒绝', async () => {
      const response = await context.request.post(WEB + '/api/sessions', {
        headers: { Origin: 'https://evil.example' }, data: { title: '不应创建的会话' },
      })
      assert.equal(response.status(), 403)
      const sessions = await page.evaluate(async () => (await fetch('/api/sessions')).json())
      assert(!sessions.some(item => item.title === '不应创建的会话'))
    })
    await page.screenshot({ path: path.join(OUT, 'Cookie登录页面.png'), fullPage: true })
    await check('实际退出按钮清除Cookie且受保护接口返回401', async () => {
      await page.locator('.ant-drawer-close').click()
      await page.locator('.user-avatar-wrapper').click()
      await page.getByText('退出登录', { exact: true }).click()
      await page.waitForURL('**/login')
      assert(!(await context.cookies(WEB)).some(c => c.name === 'auth_session'))
      assert.equal((await context.request.get(WEB + '/api/sessions')).status(), 401)
      await page.goto(WEB + '/chat')
      await page.waitForURL('**/login')
    })
    await check('退出后切换乙用户不会显示甲的会话', async () => {
      await login('cookie_user_b')
      await page.getByText('乙的验收会话', { exact: true }).first().waitFor()
      assert.equal(await page.getByText('甲的验收会话', { exact: true }).count(), 0)
    })
    await check('请求不携带Authorization且页面无运行错误', async () => {
      assert(requests.length > 0)
      assert(requests.every(r => !r.authorization_present))
      assert.deepEqual(pageErrors, [])
    })
  } catch (error) {
    await page.screenshot({ path: path.join(OUT, '浏览器失败现场.png'), fullPage: true })
    process.exitCode = 1
    console.error(error.message)
  } finally {
    const result = { date: '2026-12-02', scope: 'Chrome + 构建后的真实前端 + HTTPS隔离服务 + SQLite；正式任务订阅接口尚未实施',
      total: records.length, passed: records.filter(r => r.passed).length, records, cookieMetadata, requests, pageErrors }
    fs.writeFileSync(path.join(OUT, '浏览器验收.json'), JSON.stringify(result, null, 2))
    console.log(JSON.stringify({ total: result.total, passed: result.passed }))
    await browser.close()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
