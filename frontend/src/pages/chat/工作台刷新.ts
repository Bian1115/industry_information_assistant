import type { TaskEnvelope } from './任务订阅'

export function refreshOnEvent(event: TaskEnvelope) {
  return event.event_type === 'task_completed' || event.event_type === 'task_failed'
    || (event.event_type === 'item_completed' && ['stage', 'round'].includes(event.item_type || ''))
}

/** 页面为每个选中的任务创建实例，实例结束后旧请求不能再提交页面状态。 */
export function createWorkbenchRefresh<T>(
  load: () => Promise<T>, onValue: (value: T) => void, onError: () => void,
  onLoading: (loading: boolean) => void = () => {},
) {
  const delays = [2000, 4000, 8000]
  let closed = false
  let running = false
  let pending = false
  let lastStart = -Infinity
  let timer: ReturnType<typeof setTimeout> | undefined

  function request() {
    if (closed) return
    pending = true
    if (running || timer !== undefined) return
    const wait = lastStart + 3000 - Date.now()
    if (wait > 0) {
      timer = setTimeout(() => { timer = undefined; request() }, wait)
    } else {
      pending = false
      running = true
      lastStart = Date.now()
      onLoading(true)
      void read(0)
    }
  }

  async function read(attempt: number) {
    try {
      const result = await load()
      if (closed) return
      onValue(result)
    } catch {
      if (closed) return
      if (attempt < delays.length) {
        timer = setTimeout(() => { timer = undefined; void read(attempt + 1) }, delays[attempt])
        return
      }
      onError()
    }
    running = false
    onLoading(false)
    if (pending) request()
  }

  return { request, close() { closed = true; clearTimeout(timer) } }
}
