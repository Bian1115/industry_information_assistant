import { memo, useEffect, useState } from 'react'
import Markdown from '@/components/markdown'
import { createMarkdownRefresh } from './流式正文调度'

const ParsedMarkdown = memo(function ParsedMarkdown({ value }: { value: string }) {
  return <Markdown value={value} />
})

export default function StreamingMarkdown({ value, streaming }: { value: string; streaming: boolean }) {
  const [visible, setVisible] = useState(value)
  const [refresh] = useState(() => createMarkdownRefresh(value, setVisible))
  useEffect(() => refresh.stop, [refresh])
  useEffect(() => {
    refresh.update(value, streaming)
  }, [refresh, value, streaming])
  return <ParsedMarkdown value={streaming ? visible : value} />
}
