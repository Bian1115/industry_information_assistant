import { useCallback, useSyncExternalStore } from 'react'
import type { ResearchStore } from './研究过程仓库'

export function useResearch(store: ResearchStore, taskId: string) {
  const subscribe = useCallback((notify: () => void) => store.subscribe(taskId, notify), [store, taskId])
  const read = useCallback(() => store.read(taskId), [store, taskId])
  return useSyncExternalStore(subscribe, read)
}
