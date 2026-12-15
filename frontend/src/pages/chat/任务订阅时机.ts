import { ChatRole, ChatType } from '@/configs'

export const isActiveTask = (item: API.ChatItem) =>
  item.researchStatus === 'running' || item.researchStatus === 'queued'

export function initialSubscription(item: API.ChatItem) {
  if (item.role !== ChatRole.Assistant || !item.runId) return null
  if (isActiveTask(item)) return 'active'
  if (item.type === ChatType.Normal && !item.content && ['cancelled', 'failed'].includes(item.researchStatus || '')) {
    return 'history'
  }
  return null
}

export function activeTask(items: API.ChatItem[]) {
  return [...items].reverse().find(item => item.role === ChatRole.Assistant && item.runId && isActiveTask(item))
}
