/* 离线验证审核展示，使用现有 TypeScript 编译器与 Node 内置测试工具。 */
const assert = require('node:assert/strict')
const { test } = require('node:test')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const ts = require('typescript')

const source = fs.readFileSync(path.join(__dirname, '../src/pages/chat/component/研究过程/审核结果.ts'), 'utf8')
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS } })
const context = { exports: {} }
vm.runInNewContext(compiled.outputText, context)
const { formatResearchReview } = context.exports

test('明确的返工结论优先于高分和 passed 字段', () => {
  for (const verdict of ['needs_revision', 'major_issues']) {
    const review = formatResearchReview({ quality_score: 9, verdict, passed: true })
    assert.equal(review.passed, false)
    assert.match(review.text, /需要修订/)
    assert.doesNotMatch(review.text, /审核通过/)
  }
  assert.equal(formatResearchReview({ quality_score: 9, passed: false }).passed, false)
})

test('三维百分制与实际引用核验字段一起展示', () => {
  const review = formatResearchReview({
    quality_score: 80, verdict: 'pass', quality_dimension_scores: { readability: 80, comprehensiveness: 70, depth: 90 },
    citation_verification: { status: 'passed', supported_count: 1, review_count: 0, claims: [{}] },
  })
  assert.equal(review.passed, true)
  assert.match(review.text, /80\/100/)
  assert.match(review.text, /可读性 80\/100；全面性 70\/100；深度 90\/100/)
  assert.match(review.text, /核验通过；支持 1\/1；待复核 0/)
})

test('缺失和关闭的引用核验保留未核验及未知计数', () => {
  const missing = formatResearchReview({}).text
  assert.match(missing, /未评分/)
  assert.match(missing, /未核验；支持 —\/—/)
  const disabled = formatResearchReview({ citation_verification: { status: 'not_executed' } }).text
  assert.match(disabled, /未执行核验/)
  assert.doesNotMatch(missing + disabled, /核验通过/)
})

test('核验发现待复核问题时显示计数以及审核的严重问题数', () => {
  const review = formatResearchReview({ quality_score: 0, verdict: 'major_issues', critical_issues: 1, major_issues: 2,
    citation_verification: { status: 'rejected', supported_count: 1, review_count: 2, claims: [{}, {}, {}] },
  })
  assert.match(review.text, /未通过；支持 1\/3；待复核 2/)
  assert.match(review.text, /严重问题 1 项，主要问题 2 项/)
  assert.equal(review.passed, false)
})
