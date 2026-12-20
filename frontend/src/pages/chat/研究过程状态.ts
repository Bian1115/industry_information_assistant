import type { TaskEnvelope } from './任务订阅'

export type ItemStatus = 'waiting' | 'running' | 'completed' | 'failed' | 'interrupted'
export type TaskStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
type Fields = TaskEnvelope['payload']
type Counts = { queries: number; sources: number; facts: number; references: number }
export type SectionHeading = { section_id: string; index: number; title: string }

export interface ResearchItem {
  id: string
  kind: string
  parent: string | null
  firstSeq: number
  status: ItemStatus
  text: string
  attempt: number
  taskAttempt: number
  payload: Fields
  outputComplete?: boolean
  retry?: { attempt: number; nextId?: string; reason?: string }
}

export interface ResearchState {
  taskId: string
  status: TaskStatus
  taskAttempt: number
  lastSeq: number
  items: Record<string, ResearchItem>
  children: Record<string, string[]>
  sections: SectionHeading[]
  chapterIds: Record<string, string[]>
  identities: Record<string, string>
  retrySources: Record<string, string>
  currentStage?: string
  reason?: string
  resumed: boolean
  finalReport?: string
  references?: API.Reference[]
  counts?: Counts
  documents: Record<string, true>
  evidence: Record<string, true>
  hasProcess: boolean
}

export const emptyResearch = (taskId: string): ResearchState => ({
  taskId, status: 'queued', taskAttempt: 0, lastSeq: 0,
  items: {}, children: {}, sections: [], chapterIds: {}, identities: {}, retrySources: {},
  resumed: false, documents: {}, evidence: {}, hasProcess: false,
})
const lifecycle = new Set(['item_started', 'content_delta', 'content_completed',
  'item_completed', 'item_failed', 'evidence_rejected', 'retrying'])
const displayKinds = new Set(['stage', 'plan', 'plan_section', 'round', 'search', 'webpage', 'webpage_batch',
  'evidence', 'section', 'synthesis', 'citation_check', 'review', 'notice', 'report', 'revision', 'length_repair'])
const interrupted = (item: ResearchItem) => item.status === 'running' ? { ...item, status: 'interrupted' as const } : item
const resumesStage = (item: ResearchItem, taskAttempt: number) => taskAttempt > item.taskAttempt
  && (item.status === 'failed' || item.status === 'interrupted')
const placeholder = (id: string, seq: number): ResearchItem => ({
  id, firstSeq: seq, kind: '', parent: null, status: 'waiting', text: '', attempt: 0, taskAttempt: 0, payload: {},
})

export function applyTaskEvent(state: ResearchState, event: TaskEnvelope): ResearchState {
  if (event.task_id !== state.taskId) return state
  const next = { ...state, lastSeq: event.seq }
  const { event_type: type, item_type: kind, item_id: id, parent_item_id: parent, payload } = event
  const terminal = type === 'task_completed' || type === 'task_failed'
  const opening = type === 'item_started'
  const taskAttempt = Number(payload.task_attempt || (kind === 'task' ? event.attempt : 0))
  const takeover = taskAttempt > state.taskAttempt && state.taskAttempt > 0
  if (terminal || takeover) {
    next.items = Object.fromEntries(Object.entries(state.items).map(([key, item]) => [key, interrupted(item)]))
  }
  next.taskAttempt = Math.max(taskAttempt, state.taskAttempt)
  if (terminal) {
    next.status = type === 'task_completed' ? 'completed' : payload.error_code === 'cancelled' ? 'cancelled' : 'failed'
    next.reason = payload.reason
    if (typeof payload.final_report === 'string') next.finalReport = payload.final_report
    if (Array.isArray(payload.references)) next.references = payload.references
    return next
  }
  if (!id || !kind || !lifecycle.has(type)) return next
  if (kind === 'task') {
    if (opening || type === 'retrying') next.status = 'running'
    next.resumed ||= Boolean(payload.resumed)
    return next
  }
  if (!displayKinds.has(kind)) return next
  next.status = 'running'
  next.hasProcess = true
  const previous = next.items[id] || placeholder(id, event.seq)
  const sectionId = payload.section_id || previous.payload.section_id
  const identity = sectionId && kind === 'section' ? 'section:' + sectionId : payload.logical_id
  next.items = { ...next.items }
  if (opening) {
    const priorIds = [state.retrySources[id], identity && state.identities[identity]]
    for (const prior of priorIds) {
      if (prior && prior !== id && next.items[prior]) {
        next.items[prior] = interrupted(next.items[prior])
        // 拆批或对象重试时，保留旧块与已采纳的子证据，仅关闭仍在输出的子块。
        const stack = [...(state.children[prior] || [])]
        while (stack.length) {
          const child = stack.pop()!
          next.items[child] = interrupted(next.items[child])
          stack.push(...(state.children[child] || []))
        }
      }
    }
    if (identity) next.identities = { ...state.identities, [identity]: id }
  }
  if (parent && !next.items[parent]) next.items[parent] = placeholder(parent, event.seq)
  const parentKey = parent || ''
  if (!previous.kind) next.children = { ...state.children, [parentKey]: [...(state.children[parentKey] || []), id] }
  const item: ResearchItem = {
    ...previous, kind, parent, attempt: event.attempt, taskAttempt,
    payload: type === 'content_delta' ? previous.payload : { ...previous.payload, ...payload },
  }
  if (opening || type === 'content_delta') {
    if (taskAttempt > previous.taskAttempt
        && (previous.status === 'completed' || previous.status === 'interrupted' || previous.status === 'failed')) {
      item.text = ''
      item.outputComplete = undefined
    }
    item.status = 'running'
  }
  const stageResumed = kind === 'stage' && resumesStage(previous, taskAttempt)
  if (stageResumed) item.status = 'running'
  if (type === 'content_delta') item.text += payload.text || ''
  if (type === 'content_completed' || type === 'item_completed') {
    if (typeof payload.content === 'string') item.text = payload.content
    item.outputComplete = true
    if (kind !== 'section' || type === 'item_completed') item.status = 'completed'
    // 网页读取完成后，其证据仍在输出，由各证据自己的事件更新。
  }
  if (type === 'item_failed' || type === 'evidence_rejected') item.status = 'failed'
  if (kind === 'plan' && type === 'content_completed' && Array.isArray(payload.outline)) {
    for (const childId of state.children[id] || []) {
      const child = state.items[childId]
      const accepted = payload.outline[Number(child.payload.index) - 1]
      if (accepted) next.items[childId] = { ...child, text: accepted.description ?? child.text,
        payload: { ...child.payload, title: accepted.title ?? child.payload.title } }
    }
  }
  if (type === 'retrying') {
    item.retry = { attempt: payload.attempt, nextId: payload.next_item_id, reason: payload.reason }
    if (payload.next_item_id) next.retrySources = { ...state.retrySources, [payload.next_item_id]: id }
  }
  next.items[id] = item
  if (kind === 'stage' && (opening || stageResumed)) {
    next.currentStage = id
    if (Array.isArray(payload.sections)) next.sections = payload.sections
  }
  // 账本可能已跳过旧执行保存过的阶段开始事件，此时子对象也能表明该阶段已续跑。
  let ancestor = parent ? next.items[parent] : undefined
  while (ancestor && ancestor.kind !== 'stage') {
    ancestor = ancestor.parent ? next.items[ancestor.parent] : undefined
  }
  if (ancestor && resumesStage(ancestor, taskAttempt)) {
    next.items[ancestor.id] = { ...ancestor, status: 'running', taskAttempt }
    next.currentStage = ancestor.id
  }
  if (kind === 'section' && sectionId && !state.chapterIds[sectionId]?.includes(id)) {
    next.chapterIds = { ...state.chapterIds, [sectionId]: [...(state.chapterIds[sectionId] || []), id] }
  }

  if (payload.progress && kind === 'stage') next.counts = { ...payload.progress }
  if (kind === 'webpage' && type === 'item_completed' && payload.document_id && !state.documents[payload.document_id]) {
    next.documents = { ...state.documents, [payload.document_id]: true }
    next.counts = { ...getCounts(next), sources: getCounts(next).sources + 1 }
  }
  if (kind === 'evidence' && type === 'content_completed' && !payload.duplicate
      && payload.evidence_id && !state.evidence[payload.evidence_id]) {
    next.evidence = { ...state.evidence, [payload.evidence_id]: true }
    next.counts = { ...getCounts(next), facts: getCounts(next).facts + 1 }
  }
  if (kind === 'search' && type === 'item_completed' && typeof payload.queries_used === 'number') {
    next.counts = { ...getCounts(next), queries: payload.queries_used }
  }
  if (kind === 'report' && type === 'item_completed' && typeof payload.references_count === 'number') {
    next.counts = { ...getCounts(next), references: payload.references_count }
  }
  return next
}

function getCounts(state: ResearchState): Counts {
  return state.counts || { queries: 0, sources: 0, facts: 0, references: 0 }
}

export function ordered(items: ResearchItem[]) {
  return items.sort((a, b) => (a.payload.index ?? Infinity) - (b.payload.index ?? Infinity) || a.firstSeq - b.firstSeq)
}

export function childrenOf(state: ResearchState, id: string) {
  return ordered((state.children[id] || []).map(key => state.items[key]))
}

export function descendants(state: ResearchState, id: string, kind: string): ResearchItem[] {
  return childrenOf(state, id).flatMap(child => child.kind === kind ? [child] : descendants(state, child.id, kind))
}

export function currentChapters(state: ResearchState) {
  return state.sections.map(heading => {
    const items = (state.chapterIds[heading.section_id] || []).map(id => state.items[id])
    const current = items.at(-1)
    return { heading, items, current }
  })
}

export function roundStats(state: ResearchState, round: ResearchItem) {
  const pages = descendants(state, round.id, 'webpage')
  const saved = new Set(pages.flatMap(page => descendants(state, page.id, 'evidence'))
    .filter(item => item.status === 'completed' && !item.payload.duplicate).map(item => item.payload.evidence_id).filter(Boolean))
  return {
    pagesStarted: pages.length,
    pagesRead: round.payload.stats?.pages_read ?? new Set(pages.map(page => page.payload.document_id).filter(Boolean)).size,
    evidenceSaved: round.payload.stats?.evidence_saved ?? saved.size,
  }
}

export const roundExpanded = (state: ResearchState, round: ResearchItem) =>
  round.status === 'running' || (round.status === 'completed' && round.parent === state.currentStage)

export function visibleEvidence(items: ResearchItem[], limit: number, expanded: boolean) {
  return expanded ? items : items.filter((item, index) => index < limit || item.status === 'running')
}

const rejection: Record<string, string> = {
  sentence_not_found: '未找到对应原文', invalid_section: '关联章节无效',
  invalid_requirement: '关联要求无效', out_of_scope: '来源不在允许的网站范围内',
  invalid_format: '格式不完整', truncated: '未完成',
}

export function evidenceWarning(item: ResearchItem) {
  if (item.status === 'interrupted') return '⚠ 未完成 · 该条未用于报告写作'
  if (item.status !== 'failed') return ''
  return `⚠ ${rejection[item.payload.reason_code] || '未通过校验'} · 该条未用于报告写作`
}

export function reportProjection(state: ResearchState, saved = '') {
  return { report: state.finalReport ?? saved, chapters: currentChapters(state) }
}
