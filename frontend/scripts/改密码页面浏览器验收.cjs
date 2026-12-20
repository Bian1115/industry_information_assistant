/* 构建后的真实页面、HTTPS Cookie、三个独立浏览器上下文；只使用隔离测试用户。 */
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const { chromium } = require('/Users/bxy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright')
const OUT = path.resolve(process.argv[2])
const WEB = 'https://localhost:18443'
const OLD = 'Cookie-test-password-2026'
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r }); return { promise, resolve } }

async function main() {
  const records = [], requests = [], pageErrors = []
  const browser = await chromium.launch({ headless: true, channel: 'chrome' })
  const contexts = await Promise.all([0, 1, 2].map(() => browser.newContext({ ignoreHTTPSErrors: true, viewport: { width: 1440, height: 960 } })))
  const pages = await Promise.all(contexts.map(c => c.newPage()))
  const [a, b, c] = pages
  pages.forEach((page, index) => {
    page.setDefaultTimeout(10000)
    page.on('pageerror', e => pageErrors.push(e.message))
    page.on('request', r => {
      if (r.url().startsWith(WEB + '/api/')) requests.push({ browser: index, method: r.method(), path: new URL(r.url()).pathname })
    })
  })
  async function check(name, work) {
    console.log('验收：' + name)
    try { await work(); records.push({ name, passed: true }) }
    catch (error) { records.push({ name, passed: false, error: error.message }); throw error }
  }
  async function login(page, user, password, target = '/chat') {
    await page.getByPlaceholder('用户名或邮箱').fill(user)
    await page.getByPlaceholder('密码', { exact: true }).fill(password)
    await page.getByRole('button', { name: /^登\s*录$/ }).click()
    await page.waitForURL('**' + target)
  }
  async function fill(page, old, next, confirm = next) {
    await page.getByLabel('当前密码', { exact: true }).fill(old)
    await page.getByLabel('新密码', { exact: true }).fill(next)
    await page.getByLabel('确认新密码', { exact: true }).fill(confirm)
  }
  const submit = page => page.getByRole('button', { name: '保存修改' }).click()
  const me = page => page.evaluate(async () => (await fetch('/api/auth/me')).status)
  const changes = () => requests.filter(r => r.path === '/api/auth/change-password').length
  let cookieMetadata = []
  try {
    await check('未登录不能访问改密码页，登录后返回原页面', async () => {
      await a.goto(WEB + '/account/password'); await a.waitForURL('**/login')
      await login(a, 'cookie_user_a', OLD, '/account/password')
      await a.getByRole('heading', { name: '修改密码' }).waitFor()
    })
    await check('同账号两处登录和另一账号登录均有效，账户菜单可进入页面', async () => {
      await b.goto(WEB + '/chat'); await login(b, 'cookie_user_a', OLD)
      await c.goto(WEB + '/chat'); await login(c, 'cookie_user_b', OLD)
      await a.getByRole('button', { name: '返回聊天' }).click()
      await a.getByRole('button', { name: '账户菜单' }).click()
      await a.getByText('修改密码', { exact: true }).click()
      await a.getByRole('heading', { name: '修改密码' }).waitFor()
      assert.deepEqual(await Promise.all(pages.map(me)), [200, 200, 200])
    })
    await check('空字段、长度错误、字母及全角数字在前端被拒绝', async () => {
      const before = changes()
      await submit(a); await a.getByText('请输入当前密码', { exact: true }).waitFor()
      for (const invalid of ['12345', '1234567', '12345a', '１２３４５６']) {
        await fill(a, OLD, invalid); await submit(a)
        await a.getByText('密码必须为6位数字（0–9）', { exact: true }).waitFor()
      }
      assert.equal(changes(), before)
    })
    await check('两次新密码不一致时不发送请求', async () => {
      const before = changes()
      await fill(a, OLD, '012345', '123456'); await submit(a)
      await a.getByText('两次输入的新密码不一致', { exact: true }).waitFor()
      assert.equal(changes(), before)
    })
    await check('当前密码错误显示字段提示，原登录仍可用', async () => {
      await fill(a, 'wrong-old', '012345'); await submit(a)
      await a.getByText('当前密码错误', { exact: true }).waitFor()
      assert.deepEqual(await Promise.all([me(a), me(b)]), [200, 200])
    })
    await check('合法修改只发一次请求、保留前导零，成功后清空表单', async () => {
      const before = changes(), entered = deferred(), release = deferred()
      await a.route('**/api/auth/change-password', async route => { entered.resolve(); await release.promise; await route.continue() })
      await fill(a, OLD, '012345'); await submit(a); await entered.promise
      assert(await a.getByRole('button', { name: '修改中…' }).isDisabled())
      assert(await a.getByLabel('新密码', { exact: true }).isDisabled())
      assert.equal(changes(), before + 1)
      release.resolve()
      await a.getByRole('status').filter({ hasText: '密码修改成功' }).waitFor()
      await a.unroute('**/api/auth/change-password')
      assert.equal(changes(), before + 1)
      for (const label of ['当前密码', '新密码', '确认新密码']) assert.equal(await a.getByLabel(label, { exact: true }).inputValue(), '')
    })
    await check('B3：当前浏览器200、其他旧登录401、另一账号200', async () => {
      assert.deepEqual(await Promise.all(pages.map(me)), [200, 401, 200])
      await b.getByText('研究与对话历史', { exact: true }).click()
      await b.waitForURL('**/login')
      await b.getByText('登录已失效，请重新登录', { exact: true }).waitFor()
      cookieMetadata = (await contexts[0].cookies(WEB)).map(({ value, ...rest }) => rest)
      const credential = cookieMetadata.find(x => x.name === 'auth_session')
      assert(credential.httpOnly && credential.secure && credential.sameSite === 'Lax')
    })
    await check('旧密码登录失败，新密码可重新登录', async () => {
      await b.getByPlaceholder('用户名或邮箱').fill('cookie_user_a')
      await b.getByPlaceholder('密码', { exact: true }).fill(OLD)
      const response = b.waitForResponse(r => r.url().endsWith('/api/auth/login'))
      await b.getByRole('button', { name: /^登\s*录$/ }).click()
      assert.equal((await response).status(), 401)
      await login(b, 'cookie_user_a', '012345')
    })
    await check('新旧密码相同时前端拒绝，刷新仍保持登录', async () => {
      await a.reload(); await a.getByRole('heading', { name: '修改密码' }).waitFor()
      const before = changes()
      await fill(a, '012345', '012345'); await submit(a)
      await a.getByText('新密码不能与当前密码相同', { exact: true }).waitFor()
      assert.equal(changes(), before)
      assert.equal(await me(a), 200)
    })
    await check('故障注入：改密期间普通请求401不误踢出，成功后新请求正常', async () => {
      const entered = deferred(), release = deferred()
      await a.route('**/api/auth/change-password', async route => { entered.resolve(); await release.promise; await route.continue() })
      await a.route(/\/api\/sessions(?:\?|$)/, route => route.fulfill({ status: 401, contentType: 'application/json', body: '{"detail":"旧请求凭证已失效"}' }))
      await fill(a, '012345', '000001'); await submit(a); await entered.promise
      const rejected = a.waitForResponse(r => new URL(r.url()).pathname === '/api/sessions' && r.status() === 401)
      await a.getByText('研究与对话历史', { exact: true }).click(); await rejected
      await a.locator('.ant-drawer-close').click()
      assert.equal(new URL(a.url()).pathname, '/account/password')
      release.resolve()
      await a.getByRole('status').filter({ hasText: '密码修改成功' }).waitFor()
      await a.unroute('**/api/auth/change-password'); await a.unroute(/\/api\/sessions(?:\?|$)/)
      assert.equal(await me(a), 200)
      await a.getByText('研究与对话历史', { exact: true }).click()
      await a.getByText('甲的验收会话', { exact: true }).waitFor()
      await a.locator('.ant-drawer-close').click()
    })
    await check('故障注入：网络失败显示结果不确定且不自动重试', async () => {
      await c.goto(WEB + '/account/password')
      await c.route('**/api/auth/change-password', route => route.abort('failed'))
      const before = changes()
      await fill(c, OLD, '345678'); await submit(c)
      await c.getByText('未能确认修改结果，密码可能已修改。请重新登录确认，不要重复提交。', { exact: true }).waitFor()
      assert.equal(changes(), before + 1)
      assert.equal(await me(c), 200)
      await c.unroute('**/api/auth/change-password')
    })
    await check('页面切换清空密码，桌面和手机布局无横向溢出', async () => {
      await fill(a, '000001', '234567')
      await a.getByRole('button', { name: '返回聊天' }).click()
      await a.getByRole('button', { name: '账户菜单' }).click()
      await a.getByText('修改密码', { exact: true }).click()
      assert.equal(await a.getByLabel('当前密码', { exact: true }).inputValue(), '')
      await a.getByRole('menu').waitFor({ state: 'hidden' })
      await a.screenshot({ path: path.join(OUT, '改密码页面-桌面端.png'), fullPage: true })
      await a.setViewportSize({ width: 390, height: 844 })
      assert(await a.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
      await a.screenshot({ path: path.join(OUT, '改密码页面-移动端.png'), fullPage: true })
    })
    await check('密码和登录凭证不进入网页存储，无页面运行错误', async () => {
      for (const page of pages) {
        const storage = await page.evaluate(() => JSON.stringify({ local: { ...localStorage }, session: { ...sessionStorage } }))
        for (const secret of [OLD, '012345', '000001']) assert(!storage.includes(secret))
        assert(!(await page.evaluate(() => document.cookie)).includes('auth_session'))
      }
      assert.deepEqual(pageErrors, [])
    })
  } catch (error) {
    process.exitCode = 1; console.error(error.message)
    await a.screenshot({ path: path.join(OUT, '浏览器失败现场.png'), fullPage: true })
  } finally {
    const result = { date: '2026-12-03', scope: 'Chrome + HTTPS隔离SQLite + 三个独立浏览器上下文；401竞态与断网用例为故障注入', total: records.length, passed: records.filter(r => r.passed).length, records, cookieMetadata, requests, pageErrors }
    fs.writeFileSync(path.join(OUT, '改密码浏览器验收.json'), JSON.stringify(result, null, 2))
    console.log(JSON.stringify({ total: result.total, passed: result.passed }))
    await browser.close()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
