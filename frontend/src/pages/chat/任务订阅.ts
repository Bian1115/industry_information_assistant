/**
 * 任务事件订阅：原生 EventSource，同源自动携带登录 Cookie。
 *
 * - 后端先补发已入库事件再推送新事件；SSE 的 id 即任务内序号。
 * - 浏览器自动重连时带 Last-Event-ID，后端只补发之后的事件；这里再按序号去重。
 * - 发现跳号（理论上不应出现）时关闭并从最后序号重新订阅。
 * - 收到 task_completed / task_failed 后关闭订阅。
 * - 后端或代理返回 5xx 时，原生 EventSource 会永久停止重连；这里改为探测任务地址：
 *   401/403/404 视为不可用并结束，其余（5xx、网络错误）每 3 秒重试，最多约 5 分钟。
 * - 看门狗：45 秒（3 个心跳周期）什么都没收到，视为连接已失效，提示重连并从最后序号重新订阅。
 *   用于后端被强制断开而代理（如 Vite 开发代理）没有把断开传给浏览器、或连接半开的情况。
 * - 300 秒空闲关闭和“重新连接”按钮属于步骤 5，这里不做。
 */
import { taskStreamUrl } from '@/api/session'
import type { ResearchEvent } from './research-events'

export interface TaskEnvelope {
  task_id: string
  seq: number
  intent_id: string
  event_type: string
  item_id: string | null
  parent_item_id: string | null
  item_type: string | null
  attempt: number
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  payload: Record<string, any>
  created_at: string
}

export type ConnectionState = 'connected' | 'reconnecting'
export type EndReason = 'terminal' | 'unavailable' | 'closed'

export interface TaskSubscription {
  close: () => void
  lastSeq: () => number
}

const TERMINAL = new Set(['task_completed', 'task_failed'])
const RETRY_MS = 3000
const MAX_RETRIES = 100
const WATCHDOG_MS = 45000

/** 判断订阅为何被浏览器关闭：任务确实不可访问，还是暂时连不上后端。 */
async function taskReachable(url: string): Promise<'gone' | 'retry'> {
  try {
    const response = await fetch(url, { credentials: 'same-origin', headers: { Accept: 'application/json' } })
    return [401, 403, 404].includes(response.status) ? 'gone' : 'retry'
  } catch {
    return 'retry'
  }
}

export function subscribeTask(options: {
  sessionId: string
  taskId: string
  afterSeq?: number
  onEvent: (event: TaskEnvelope) => void | Promise<void>
  onConnection?: (state: ConnectionState) => void
  onEnd?: (reason: EndReason) => void
}): TaskSubscription {
  let last = options.afterSeq || 0
  let source: EventSource | null = null
  let ended = false
  let retries = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  let watchdog: ReturnType<typeof setTimeout> | undefined
  const statusUrl = taskStreamUrl(options.sessionId, options.taskId).replace(/\/stream$/, '')
  // 事件处理可能是异步的；串成一条链，保证按序号顺序处理。
  let queue: Promise<void> = Promise.resolve()

  const finish = (reason: EndReason) => {
    if (ended) return
    ended = true
    clearTimeout(timer)
    clearTimeout(watchdog)
    source?.close()
    source = null
    queue = queue.then(() => options.onEnd?.(reason))
  }

  // 每收到消息重新计时；超时说明连接已失效但浏览器没有察觉。
  const arm = (current: EventSource) => {
    clearTimeout(watchdog)
    watchdog = setTimeout(() => {
      if (ended || source !== current) return
      console.warn(`[任务订阅] ${WATCHDOG_MS / 1000} 秒未收到任何消息，从 ${last} 重新订阅`)
      options.onConnection?.('reconnecting')
      open()
    }, WATCHDOG_MS)
  }

  const open = () => {
    source?.close()
    clearTimeout(timer)
    const current = new EventSource(taskStreamUrl(options.sessionId, options.taskId, last), { withCredentials: true })
    source = current
    arm(current)
    current.onopen = () => {
      retries = 0
      arm(current)
      options.onConnection?.('connected')
    }
    current.addEventListener('heartbeat', () => {
      if (ended || source !== current) return
      arm(current)
      options.onConnection?.('connected')
    })
    current.onmessage = (message: MessageEvent<string>) => {
      if (ended || source !== current) return
      arm(current)
      let event: TaskEnvelope
      try {
        event = JSON.parse(message.data)
      } catch {
        console.warn('[任务订阅] 无法解析事件', message.data)
        return
      }
      if (event.seq <= last) return
      if (event.seq > last + 1) {
        console.warn(`[任务订阅] 序号跳号 ${last} → ${event.seq}，从 ${last} 重新订阅`)
        open()
        return
      }
      last = event.seq
      queue = queue.then(() => options.onEvent(event)).catch(error => console.error('[任务订阅] 事件处理失败', error))
      if (TERMINAL.has(event.event_type)) finish('terminal')
    }
    current.onerror = () => {
      if (ended || source !== current) return
      options.onConnection?.('reconnecting')
      if (current.readyState !== EventSource.CLOSED) return
      // CLOSED：收到非 200 或非事件流，浏览器不会再自动重连，由这里判断是否重试。
      current.close()
      void taskReachable(statusUrl).then(result => {
        if (ended || source !== current) return
        if (result === 'gone' || ++retries > MAX_RETRIES) finish('unavailable')
        else timer = setTimeout(() => { if (!ended && source === current) open() }, RETRY_MS)
      })
    }
  }

  open()
  return {
    close: () => finish('closed'),
    lastSeq: () => last,
  }
}

/**
 * 把任务事件转成现有研究页面处理函数使用的结构。
 * 仅为步骤 3 保证页面可用；步骤 5 按对象重做显示时删除。
 */
export function toResearchEvent(event: TaskEnvelope, sessionId: string): ResearchEvent {
  const data = { ...event.payload }
  let type = event.event_type
  if (type === 'task_completed') type = 'research_complete'
  if (type === 'task_failed') {
    type = data.error_code === 'cancelled' ? 'research_cancelled' : 'error'
    data.content = data.reason || data.message || '研究执行失败'
    data.message = data.content
  }
  return {
    version: 1,
    event_id: event.intent_id,
    type,
    session_id: sessionId,
    run_id: event.task_id,
    turn_id: null,
    seq: event.seq,
    timestamp: event.created_at,
    data,
  }
}
