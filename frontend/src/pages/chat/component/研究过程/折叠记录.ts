import { useState } from 'react'

const keyFor = (taskId: string, itemId: string) => `research-fold/${taskId}/${itemId}`

export function readFold(taskId: string, itemId: string) {
  try {
    const value = localStorage.getItem(keyFor(taskId, itemId))
    return value === 'open' ? true : value === 'closed' ? false : undefined
  } catch {
    return undefined
  }
}

export function writeFold(taskId: string, itemId: string, open: boolean) {
  try {
    localStorage.setItem(keyFor(taskId, itemId), open ? 'open' : 'closed')
  } catch {
    // 浏览器禁用存储时，当前页面仍可切换，重开使用事件默认值。
  }
}

export function useFold(taskId: string, itemId: string, defaultOpen: boolean): [boolean, (open: boolean) => void] {
  const [saved, setSaved] = useState(() => readFold(taskId, itemId))
  return [saved ?? defaultOpen, open => { setSaved(open); writeFold(taskId, itemId, open) }]
}
