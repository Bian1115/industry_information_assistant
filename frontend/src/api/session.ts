/**
 * Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
 * 未经授权，禁止转售或仿制。
 */

import { request } from './request'

// ============ 新的会话管理 API ============

export interface Session {
  id: string
  title: string
  session_type: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface Message {
  id: string
  session_id: string
  turn_id?: string | null
  /** 本轮对应的任务；研究澄清等不建任务的消息为空。 */
  task_id?: string | null
  task_type?: TaskType | null
  task_status?: TaskStatus | null
  role: 'user' | 'assistant' | 'system'
  content: string
  thinking?: string
  references_data?: Record<string, unknown>
  image_results?: Array<Record<string, unknown>>
  created_at: string
}

export interface SessionWithMessages extends Session {
  messages: Message[]
}

export interface CreateSessionParams {
  title?: string
  session_type?: 'chat' | 'deepsearch'
}

export interface UpdateSessionParams {
  title: string
}

/**
 * 获取会话列表
 */
export function getSessions(params?: { limit?: number; offset?: number; session_type?: string }) {
  return request.get<Session[]>('/sessions', { params, loading: false })
}

/**
 * 创建新会话
 */
export function createSession(params?: CreateSessionParams) {
  return request.post<Session>('/sessions', params || {}, { loading: false })
}

/**
 * 获取会话详情（包含消息）
 */
export function getSession(sessionId: string) {
  return request.get<SessionWithMessages>(`/sessions/${sessionId}`, { loading: false })
}

/**
 * 更新会话标题
 */
export function updateSession(sessionId: string, params: UpdateSessionParams) {
  return request.put<Session>(`/sessions/${sessionId}`, params, { loading: false })
}

/**
 * 删除会话
 */
export function deleteSession(sessionId: string) {
  return request.delete(`/sessions/${sessionId}`, { loading: false })
}

/**
 * 获取会话消息列表
 */
export function getMessages(sessionId: string, params?: { limit?: number; offset?: number }) {
  return request.get<Message[]>(`/sessions/${sessionId}/messages`, { params })
}

// ============ 任务 API（提交 → 订阅 → 查询 / 取消） ============

export type TaskType = 'chat' | 'research'
export type TaskStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'

export interface ChatTaskInput {
  question: string
  search_knowledge: boolean
  search_web: boolean
  /** 限定检索的知识库 ID；不传表示检索用户的全部知识库 */
  kb_ids?: string[]
}

export interface ResearchTaskInput {
  query: string
  /** 在后端配置的来源范围内进一步收窄本次研究的网站；范围外会被拒绝。 */
  allowed_domains?: string[]
}

export type SubmitTaskResult =
  | { kind: 'task'; task_id: string; status: TaskStatus; created: boolean }
  | { kind: 'clarification'; message_id: string }

export interface TaskView {
  task_id: string
  task_type: TaskType
  status: TaskStatus
  attempt: number
  last_seq: number
  error_code: string | null
  error_message: string | null
  cancel_requested: boolean
  answer_message_id: string | null
}

/** 提交问题，立即返回任务编号；同一 turn_id 重复提交返回已有任务。 */
export function submitTask(
  sessionId: string,
  params: { turn_id: string } & ({ task_type: 'chat'; input: ChatTaskInput } | { task_type: 'research'; input: ResearchTaskInput }),
) {
  return request.post<SubmitTaskResult>(`/sessions/${sessionId}/tasks`, params, { loading: false })
}

export function getTask(sessionId: string, taskId: string) {
  return request.get<TaskView>(`/sessions/${sessionId}/tasks/${taskId}`, { loading: false, cancelRepeat: false })
}

/** 只写取消请求；任务真正停止以订阅中的 task_failed(cancelled) 为准。 */
export function cancelTask(sessionId: string, taskId: string) {
  return request.post<{ task_id: string; status: TaskStatus }>(
    `/sessions/${sessionId}/tasks/${taskId}/cancel`, {}, { loading: false },
  )
}

/** EventSource 订阅地址；同源请求自动携带登录 Cookie。 */
export function taskStreamUrl(sessionId: string, taskId: string, afterSeq = 0) {
  const query = afterSeq > 0 ? `?after_seq=${afterSeq}` : ''
  return `/api/sessions/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/stream${query}`
}

// ============ 研究检查点 API ============

export interface ResearchRunState {
  progress?: { counts: { queries: number; sources: number; facts: number; references: number }; basis: 'in_progress'; node: string; attempt: number } | null
  pipeline?: 'graph'
  run_status?: string
  error?: string
  query?: string
  original_query?: string
  resolved_query?: string
  resumable?: boolean
  delivery_ready?: boolean
  delivery_pending?: boolean
  saved_result_nodes?: string[]
  run_id: string
  exists: boolean
  graph_version: string
  pending_nodes: string[]
  phase: string
  status: string
  completion_reason: string
  iteration: number
  quality_verdict: string
  /** 独立报告论断与引用核验审计；开关关闭时为 not_executed。 */
  citation_verification: Record<string, unknown>
  allowed_domains: string[]
  final_report: string
  outline: unknown[]
  draft: {
    raw_sources?: Record<string, unknown>[]
    search_budget?: Record<string, unknown>
    web_reader_attempts?: Record<string, unknown>[]
    outline: unknown[]
    facts: unknown[]
    references: unknown[]
    knowledge_graph: unknown
    final_report: string
    quality_gates: Record<string, unknown>
    node_attempts: Record<string, number>
  }
}

/** 研究工作台资料：来源、事实、检索记录、报告（检查点只读视图）。 */
export function getResearchRunState(sessionId: string, taskId: string) {
  return request.get<{ state: ResearchRunState }>(
    `/sessions/${sessionId}/tasks/${encodeURIComponent(taskId)}/research-state`,
    // 资料读取独立于订阅，失败由工作台提示。
    { loading: false, cancelRepeat: false, errorToast: false },
  )
}

export interface ResearchBundle {
  fetched_at?: string
  graph_state?: ResearchRunState
  run_status?: string
  final_report?: string
}

/** 从当前研究接口读取页面所需的资料和报告。 */
export async function getResearchBundle(sessionId: string, taskId: string): Promise<ResearchBundle> {
  const { data } = await getResearchRunState(sessionId, taskId)
  const state = data.state
  return {
    graph_state: state,
    run_status: state.run_status || state.status,
    final_report: state.draft?.final_report || state.final_report || '',
  }
}
