/** 研究事件：解析、协议状态 reducer 与审核展示。任务事件经 任务订阅.ts 转换后进入这里（步骤 5 重做显示时再收紧）。 */

// 兼容层最终要交给尚未完成类型化的旧 UI 分支，迁移完成后可收紧为 JsonValue。
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type JsonObject = Record<string, any>

/** 报告审核分数与已有引用核验分开呈现，缺少核验结果不视为通过。 */
export function formatResearchReview(content: JsonObject): { passed: boolean; text: string } {
  const score = content.quality_score
  const passed = content.verdict === 'pass'
  const lines = [
    `🔍 审核结果: 报告审核评分 ${typeof score === 'number' ? `${score}/100` : '未评分'}`,
    passed ? '✅ 审核通过' : '⚠️ 需要修订',
  ]
  const dimensions = content.quality_dimension_scores || {}
  const labels = [
    ['readability', '可读性'],
    ['comprehensiveness', '全面性'],
    ['depth', '深度'],
  ]
  const scores = labels
    .filter(([key]) => typeof dimensions[key] === 'number')
    .map(([key, label]) => `${label} ${dimensions[key]}/100`)
  if (scores.length) lines.push(scores.join('；'))

  const audit = content.citation_audit || {}
  const statusLabels: Record<string, string> = {
    passed: '通过', failed: '未通过', not_evaluated: '未核验',
    disabled: '核验已关闭', no_citations: '没有可核验引用',
  }
  const count = (value: unknown) => typeof value === 'number' && Number.isInteger(value) && value >= 0 ? String(value) : '—'
  const trace = audit.traceability || {}
  const support = audit.support || {}
  lines.push(`引用溯源（URL）：${statusLabels[trace.status] || '未核验'}；可追溯 ${count(trace.citations_verified)}/${count(trace.citations_total)}`)
  lines.push(`引用支持（论断—引用对）：${statusLabels[support.status] || '未核验'}；支持 ${count(support.supported)}/${count(support.citations_total)}；不支持 ${count(support.unsupported)}；未确认 ${count(support.unknown)}`)
  lines.push('核验范围：报告中的引用 URL，以及已抽取的行内论断—引用对；不代表全篇事实均已核验。')
  return { passed, text: lines.join('\n') }
}

export interface ResearchEventBase<TType extends string, TData extends JsonObject> {
  version: 1
  event_id: string
  type: TType
  session_id: string
  run_id: string
  turn_id?: string | null
  seq: number
  timestamp: string
  data: TData
}

export type ResearchEvent =
  | ResearchEventBase<'research_start', { query?: string; search_web?: boolean; search_local?: boolean }>
  | ResearchEventBase<'session_clarification', { question: string; content?: string }>
  | ResearchEventBase<'research_complete', { final_report?: string; references?: JsonObject[] }>
  | ResearchEventBase<'research_cancelled', { message?: string }>
  | ResearchEventBase<'error', { content?: string; error_code?: string }>
  | ResearchEventBase<'phase', { phase?: string; content?: unknown }>
  | ResearchEventBase<'research_step', { content?: JsonObject }>
  | ResearchEventBase<string, JsonObject>

export interface ResearchProtocolState {
  runId: string | null
  lastSeq: number
  status: 'idle' | 'running' | 'completed' | 'cancelled' | 'failed' | 'clarification'
  eventCount: number
}

export interface ResearchProtocolAdvance {
  state: ResearchProtocolState
  accepted: boolean
  reason: 'accepted' | 'duplicate' | 'gap' | 'run_mismatch'
  gapAfterSeq?: number
}

export const initialResearchProtocolState: ResearchProtocolState = {
  runId: null,
  lastSeq: 0,
  status: 'idle',
  eventCount: 0,
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function parseResearchSseData(text: string): ResearchEvent | null {
  if (!text || text === '[DONE]') return null
  const parsed: unknown = JSON.parse(text)
  if (!isObject(parsed) || typeof parsed.type !== 'string') {
    throw new Error('研究事件缺少 type')
  }

  if (parsed.version === 1 && isObject(parsed.data)) {
    if (typeof parsed.seq !== 'number' || typeof parsed.run_id !== 'string') {
      throw new Error('研究事件缺少 seq 或 run_id')
    }
    return parsed as ResearchEvent
  }

  throw new Error('研究事件格式不受支持')
}

/** 供旧 UI 分支逐步迁移；协议元数据不会被 data 中的同名字段覆盖。 */
export function flattenResearchEvent(event: ResearchEvent): JsonObject {
  return {
    ...event.data,
    version: event.version,
    event_id: event.event_id,
    type: event.type,
    session_id: event.session_id,
    run_id: event.run_id,
    turn_id: event.turn_id,
    seq: event.seq,
    timestamp: event.timestamp,
  }
}

export function advanceResearchProtocol(
  state: ResearchProtocolState,
  event: ResearchEvent,
): ResearchProtocolAdvance {
  if (state.runId && state.runId !== event.run_id && event.type !== 'research_start') {
    return { state, accepted: false, reason: 'run_mismatch' }
  }

  const sameRun = state.runId === event.run_id
  if (state.runId === event.run_id && event.seq > 0 && event.seq <= state.lastSeq) {
    return { state, accepted: false, reason: 'duplicate' }
  }
  if (sameRun && event.seq > state.lastSeq + 1) {
    return {
      state,
      accepted: false,
      reason: 'gap',
      gapAfterSeq: state.lastSeq,
    }
  }

  const base = sameRun || !state.runId ? state : initialResearchProtocolState
  let status = base.status
  if (event.type === 'research_start' || event.type === 'research_resumed') status = 'running'
  if (event.type === 'research_complete') status = 'completed'
  if (event.type === 'session_clarification') status = 'clarification'
  if (event.type === 'research_cancelled') status = 'cancelled'
  if (event.type === 'error') status = 'failed'
  return { state: {
    runId: event.run_id,
    lastSeq: Math.max(sameRun ? base.lastSeq : 0, event.seq),
    status,
    eventCount: base.eventCount + 1,
  }, accepted: true, reason: 'accepted' }
}

export function reduceResearchProtocol(
  state: ResearchProtocolState,
  event: ResearchEvent,
): ResearchProtocolState {
  return advanceResearchProtocol(state, event).state
}
