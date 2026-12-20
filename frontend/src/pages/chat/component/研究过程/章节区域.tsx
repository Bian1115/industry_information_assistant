import type { ResearchItem, SectionHeading } from '../../研究过程状态'
import { useFold } from './折叠记录'
import StreamingMarkdown from './流式Markdown'
import { Retry } from './网页证据'

const statuses = { waiting: '等待中', running: '撰写中', completed: '已完成', failed: '失败', interrupted: '已中断' }

export default function Chapter({ heading, item, taskId, rewrite = false }: {
  heading: SectionHeading; item?: ResearchItem; taskId: string; rewrite?: boolean
}) {
  const [open, setOpen] = useFold(taskId, item?.id || heading.section_id, item?.status !== 'completed')
  const label = `第 ${heading.index} 章 ${heading.title}${rewrite ? '（重写）' : ''}`
  return <div className="research-process__block" data-item-id={item?.id} data-item-status={item?.status || 'waiting'}>
    {item ? <button type="button" className="research-process__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
      {label} <small>{statuses[item.status]}</small>
    </button> : <div>{label} <small>{statuses.waiting}</small></div>}
    {item && <Retry item={item} />}
    {item?.status === 'failed' && <small>{item.payload.reason}</small>}
    {open && item?.text && <StreamingMarkdown value={item.text} streaming={item.status === 'running' && !item.outputComplete} />}
  </div>
}
