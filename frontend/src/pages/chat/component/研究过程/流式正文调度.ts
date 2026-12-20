export function createMarkdownRefresh(
  initial: string,
  publish: (value: string) => void,
  now = () => performance.now(),
  schedule = setTimeout,
  cancel = clearTimeout,
) {
  let visible = initial
  let latest = initial
  let refreshedAt: number | undefined
  let timer: ReturnType<typeof setTimeout> | undefined

  function flush() {
    if (visible === latest) return
    refreshedAt = now()
    visible = latest
    publish(visible)
  }

  function stop() {
    if (timer === undefined) return
    cancel(timer)
    timer = undefined
  }

  return {
    update(value: string, streaming: boolean) {
      latest = value
      if (!streaming) {
        stop()
        flush()
        return
      }
      refreshedAt ??= now()
      if (visible === latest || timer !== undefined) return
      const delay = Math.max(0, Math.ceil(200 - (now() - refreshedAt)))
      timer = schedule(() => {
        timer = undefined
        flush()
      }, delay)
    },
    stop,
  }
}
