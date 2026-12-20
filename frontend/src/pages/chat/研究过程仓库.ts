import { applyTaskEvent, emptyResearch, type ResearchState } from './研究过程状态'
import { isTerminal, type TaskEnvelope } from './任务订阅'

export function createResearchStore(
  schedule = (publish: () => void) => requestAnimationFrame(publish),
  cancel = (frame: number) => cancelAnimationFrame(frame),
) {
  const tasks = new Map<string, ResearchState>()
  const snapshots = new Map<string, ResearchState>()
  const listeners = new Map<string, Set<() => void>>()
  const pending = new Set<string>()
  const empty = emptyResearch('')
  let frame: number | undefined

  const notify = (taskId: string) => {
    const state = tasks.get(taskId)
    if (!state) return
    snapshots.set(taskId, state)
    listeners.get(taskId)?.forEach(listener => listener())
  }
  const publish = () => {
    frame = undefined
    const batch = [...pending]
    pending.clear()
    batch.forEach(notify)
  }

  return {
    read: (taskId: string) => snapshots.get(taskId) || empty,
    lastSeq: (taskId: string) => tasks.get(taskId)?.lastSeq || 0,
    apply(event: TaskEnvelope) {
      const state = tasks.get(event.task_id) || emptyResearch(event.task_id)
      tasks.set(event.task_id, applyTaskEvent(state, event))
      if (isTerminal(event)) {
        pending.delete(event.task_id)
        notify(event.task_id)
      } else {
        pending.add(event.task_id)
        frame ??= schedule(publish)
      }
    },
    subscribe(taskId: string, listener: () => void) {
      const list = listeners.get(taskId) || new Set()
      listeners.set(taskId, list)
      list.add(listener)
      return () => {
        list.delete(listener)
        if (list.size === 0) listeners.delete(taskId)
      }
    },
    clear() {
      if (frame !== undefined) cancel(frame)
      frame = undefined
      pending.clear()
      tasks.clear()
      snapshots.clear()
    },
  }
}

export type ResearchStore = ReturnType<typeof createResearchStore>
