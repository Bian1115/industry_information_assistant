import type { TaskEnvelope } from '../../任务订阅'

export function citationStatus(status: string) {
  const labels: Record<string, string> = {
    passed: '核验通过', rejected: '核验未通过', incomplete: '核验未完成',
    error: '核验出错', not_executed: '未执行核验', disabled: '核验已关闭',
  }
  return labels[status] || '未核验'
}

export function formatResearchReview(content: TaskEnvelope['payload']): { passed: boolean; text: string } {
  const score = content.quality_score
  const passed = content.verdict === 'pass'
  const lines = [
    `报告审核评分 ${typeof score === 'number' ? `${score}/100` : '未评分'}`,
    passed ? '审核通过' : '需要修订',
  ]
  const dimensions = content.quality_dimension_scores || {}
  const labels = [['readability', '可读性'], ['comprehensiveness', '全面性'], ['depth', '深度']]
  const scores = labels.filter(([key]) => typeof dimensions[key] === 'number')
    .map(([key, label]) => `${label} ${dimensions[key]}/100`)
  if (scores.length) lines.push(scores.join('；'))
  if (typeof content.critical_issues === 'number') lines.push(`严重问题 ${content.critical_issues} 项，主要问题 ${content.major_issues ?? 0} 项`)
  if (typeof content.summary === 'string' && content.summary) lines.push(content.summary)
  const verification = content.citation_verification || {}
  const count = (value: unknown) => typeof value === 'number' && Number.isInteger(value) && value >= 0 ? String(value) : '—'
  const claims = Array.isArray(verification.claims) ? verification.claims : undefined
  lines.push(`独立引用核验：${citationStatus(verification.status)}；支持 ${count(verification.supported_count)}/${count(claims?.length)}；待复核 ${count(verification.review_count)}`)
  return { passed, text: lines.join('\n') }
}
