import { descendants, roundExpanded, roundStats, type ResearchItem, type ResearchState } from '../../研究过程状态'
import Webpage, { Retry } from './网页证据'
import { useFold } from './折叠记录'

export default function CollectionRound({ state, item }: { state: ResearchState; item: ResearchItem }) {
  const [open, setOpen] = useFold(state.taskId, item.id, roundExpanded(state, item))
  const { pagesStarted, pagesRead, evidenceSaved } = roundStats(state, item)
  const label = item.status === 'completed' ? '搜集完成'
    : item.status === 'failed' ? '搜集失败' : item.status === 'interrupted' ? '搜集已中断' : '搜集中'
  const stats = `已读取 ${pagesRead} 个网页 · 保存 ${evidenceSaved} 条证据`
  return <div className="research-process__block" data-item-id={item.id}>
    <button type="button" className="research-process__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
      第 {item.payload.round || 1} 轮{label} · {item.status === 'running' && `已开始读取 ${pagesStarted} 个网页 · `}{stats}
    </button>
    <Retry item={item} />
    {item.status === 'failed' && <small>{item.payload.reason}</small>}
    {open && descendants(state, item.id, 'webpage').map(page => <Webpage key={page.id} state={state} item={page} />)}
  </div>
}
