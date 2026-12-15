import { 证据默认显示条数 } from '@/configs'
import { descendants, visibleEvidence, type ResearchItem, type ResearchState } from '../../研究过程状态'
import Evidence from './证据条目'
import { sourceLink } from './来源链接'
import { useFold } from './折叠记录'

export function Retry({ item }: { item: ResearchItem }) {
  return item.retry ? <small className="research-process__notice">重试中（第 {item.retry.attempt} 次）</small> : null
}

export default function Webpage({ state, item }: { state: ResearchState; item: ResearchItem }) {
  const [open, setOpen] = useFold(state.taskId, item.id, true)
  const [all, setAll] = useFold(state.taskId, item.id + '/evidence', false)
  const evidence = descendants(state, item.id, 'evidence')
  const batches = descendants(state, item.id, 'webpage_batch')
  const visible = visibleEvidence(evidence, 证据默认显示条数, all)
  const extra = evidence.length - visibleEvidence(evidence, 证据默认显示条数, false).length
  const href = sourceLink(item.payload.url)
  return <div className="research-process__block" data-item-id={item.id}>
    <button type="button" className="research-process__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
      {item.payload.title || '网页'}
    </button>
    {href && <a className="research-process__url" href={href} target="_blank" rel="noopener noreferrer">{href}</a>}
    <Retry item={item} />
    {item.status === 'failed' && <small>网页读取失败 · {item.payload.reason}</small>}
    {open && <>
      {batches.filter(batch => batch.retry || batch.status === 'failed').map(batch => <div key={batch.id}>
        <Retry item={batch} />
        {batch.status === 'failed' && <small>{batch.payload.reason}</small>}
      </div>)}
      {visible.map(entry => <Evidence key={entry.id} item={entry} />)}
      {extra > 0 && <button type="button" className="research-process__toggle" onClick={() => setAll(!all)} aria-expanded={all}>
        {all ? '折叠其余证据' : `展开其余 ${extra} 条`}
      </button>}
    </>}
  </div>
}
