import { taskStreamUrl } from '@/api/session'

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
export type EndReason = 'terminal' | 'unavailable' | 'login' | 'idle' | 'closed'

export interface TaskSubscription {
  close: () => void
  lastSeq: () => number
}

export const isTerminal = (event: Pick<TaskEnvelope, 'event_type'>) =>
  event.event_type === 'task_completed' || event.event_type === 'task_failed'

export function subscribeTask(options: {
  sessionId: string
  taskId: string
  afterSeq?: number
  idleMs?: number
  watchdogMs?: number
  retryMs?: number
  onEvent: (event: TaskEnvelope) => void | Promise<void>
  onConnection?: (state: ConnectionState) => void
  onEnd?: (reason: EndReason) => void
}): TaskSubscription {
  const { idleMs = 300000, watchdogMs = 45000, retryMs = 3000 } = options
  let deadline = Date.now() + idleMs
  let last = options.afterSeq ?? 0
  let source: EventSource | null = null
  let ending: EndReason | undefined
  let idle: ReturnType<typeof setTimeout>
  let retry: ReturnType<typeof setTimeout>
  let watchdog: ReturnType<typeof setTimeout>
  let probe: AbortController | undefined
  let queue = Promise.resolve()
  const streamUrl = taskStreamUrl(options.sessionId, options.taskId)
  const statusUrl = streamUrl.replace(/\/stream(?:\?.*)?$/, '')

  function disconnect() {
    clearTimeout(retry)
    clearTimeout(watchdog)
    probe?.abort()
    probe = undefined
    source?.close()
    source = null
  }

  function finish(reason: EndReason) {
    if (ending) return
    ending = reason
    clearTimeout(idle)
    disconnect()
    void queue.then(() => options.onEnd?.(reason))
  }

  function active(current?: EventSource) {
    if (ending || (current && source !== current)) return false
    if (Date.now() < deadline) return true
    finish('idle')
    return false
  }

  function armIdle() {
    clearTimeout(idle)
    idle = setTimeout(() => { if (active()) armIdle() }, Math.max(0, deadline - Date.now()))
  }

  function armWatchdog(current: EventSource) {
    clearTimeout(watchdog)
    watchdog = setTimeout(() => { if (active(current)) reconnect() }, watchdogMs)
  }

  function touch(current: EventSource) {
    deadline = Date.now() + idleMs
    armIdle()
    armWatchdog(current)
    options.onConnection?.('connected')
  }

  function reconnect() {
    options.onConnection?.('reconnecting')
    open()
  }

  async function checkStatus(current: EventSource) {
    const controller = new AbortController()
    probe = controller
    try {
      const response = await fetch(statusUrl, {
        credentials: 'same-origin', headers: { Accept: 'application/json' }, signal: controller.signal,
      })
      if (!active(current)) return
      if (response.status === 401) return finish('login')
      if (response.status === 403 || response.status === 404) return finish('unavailable')
      if (response.ok) {
        const task = await response.json()
        if (!active(current)) return
        if (['completed', 'failed', 'cancelled'].includes(task.status)
          && Number.isInteger(task.last_seq) && task.last_seq <= last) return finish('terminal')
      }
    } catch {
      // 网络或服务暂时不可用，沿用该订阅原有的空闲截止时间。
    }
    if (active(current)) retry = setTimeout(() => { if (active(current)) open() }, retryMs)
  }

  function open() {
    if (!active()) return
    disconnect()
    const current = new EventSource(taskStreamUrl(options.sessionId, options.taskId, last), { withCredentials: true })
    source = current
    armWatchdog(current)
    current.onopen = () => {
      if (active(current)) options.onConnection?.('connected')
    }
    current.addEventListener('heartbeat', () => {
      if (active(current)) touch(current)
    })
    current.onmessage = (message: MessageEvent<string>) => {
      if (!active(current)) return
      let event: TaskEnvelope
      try {
        event = JSON.parse(message.data)
      } catch {
        console.warn('[任务订阅] 无法解析任务事件')
        return
      }
      if (event?.task_id !== options.taskId || !Number.isInteger(event.seq) || !event.event_type) return
      touch(current)
      if (event.seq <= last) return
      if (event.seq !== last + 1) return reconnect()
      last = event.seq
      queue = queue.then(async () => {
        if (ending !== 'closed') await options.onEvent(event)
      }).catch(error => console.error('[任务订阅] 事件处理失败', error))
      if (isTerminal(event)) finish('terminal')
    }
    current.onerror = () => {
      if (!active(current)) return
      options.onConnection?.('reconnecting')
      if (probe) return
      current.close()
      void checkStatus(current)
    }
  }

  armIdle()
  open()
  return { close: () => finish('closed'), lastSeq: () => last }
}
