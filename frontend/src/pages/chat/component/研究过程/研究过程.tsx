import { useEffect, useState } from 'react'
import { childrenOf, currentChapters, ordered, roundStats, type ResearchItem, type ResearchState } from '../../研究过程状态'
import type { ConnectionNotice } from './连接状态'
import Chapter from './章节区域'
import CollectionRound from './搜集轮次'
import StreamingMarkdown from './流式Markdown'
import { readFold, writeFold } from './折叠记录'
import { Retry } from './网页证据'
import { citationStatus, formatResearchReview } from './审核结果'
import './研究过程.scss'

function Item({ state, item, latestWriting }: { state: ResearchState; item: ResearchItem; latestWriting?: string }) {
  const { kind, id, payload, status, text } = item
  if (kind === 'round') return <CollectionRound state={state} item={item} />
  if (['search', 'report'].includes(kind) || payload.node === 'finish') return null
  if (kind === 'section' && state.sections.length) return null
  const children = childrenOf(state, id)
  return <div className="research-process__block" data-item-id={id} data-item-status={status}>
    {payload.title && <strong>{payload.title}</strong>}
    {kind === 'stage' && status === 'completed' && <small>已完成</small>}
    {kind === 'notice' && <p>{payload.message}</p>}
    {kind === 'review' && <p className="research-evidence__text">{formatResearchReview(payload).text}</p>}
    {kind === 'citation_check' && status === 'completed' && <p>{citationStatus(payload.status)}
      {payload.repair_status && ` · 修复状态 ${payload.repair_status}`}</p>}
    {status === 'failed' && <p>失败 · {payload.reason}</p>}
    {status === 'interrupted' && <small>已中断</small>}
    <Retry item={item} />
    {text && <StreamingMarkdown value={text} streaming={status === 'running' && !item.outputComplete} />}
    {!children.length && kind === 'plan' && Array.isArray(payload.outline)
      && payload.outline.map((section, index) => <div key={section.id || index}>
        <strong>{section.title}</strong><StreamingMarkdown value={section.description || ''} streaming={false} />
      </div>)}
    {kind === 'stage' && Array.isArray(payload.sections) && currentChapters(state).map(({ heading, items }) => {
      if (!items.length && id === latestWriting) return <Chapter key={heading.section_id} heading={heading} taskId={state.taskId} />
      return items.map((entry, index) => parentStage(state, entry) === id
        ? <Chapter key={entry.id} heading={heading} item={entry} taskId={state.taskId} rewrite={index > 0} />
        : null)
    })}
    {children.map(child => <Item key={child.id} state={state} item={child} latestWriting={latestWriting} />)}
  </div>
}

function parentStage(state: ResearchState, item: ResearchItem) {
  let parent = item.parent ? state.items[item.parent] : undefined
  while (parent && parent.kind !== 'stage') parent = parent.parent ? state.items[parent.parent] : undefined
  return parent?.id
}

export default function ResearchProcess({ state, item, notice, onOpenHistory }: {
  state: ResearchState; item: API.ChatItem; notice: ConnectionNotice; onOpenHistory: (taskId: string) => void
}) {
  const taskId = item.runId!
  const status = ['completed', 'failed', 'cancelled'].includes(item.researchStatus || '')
    ? item.researchStatus : state.lastSeq ? state.status : item.researchStatus
  const active = status === 'running' || status === 'queued'
  const [manual, setManual] = useState(() => readFold(taskId, 'process'))
  const open = manual ?? active
  useEffect(() => {
    if (open && !active && !state.lastSeq) onOpenHistory(taskId)
  }, [open, active, state.lastSeq, taskId, onOpenHistory])
  const roots = ordered(Object.values(state.items).filter(entry => entry.kind
    && (!entry.parent || !state.items[entry.parent]?.kind)))
  const rounds = Object.values(state.items).filter(entry => entry.kind === 'round' && entry.status === 'completed')
  const totals = rounds.reduce((sum, round) => {
    const stats = roundStats(state, round)
    return { pages: sum.pages + stats.pagesRead, evidence: sum.evidence + stats.evidenceSaved }
  }, { pages: 0, evidence: 0 })
  const chapters = currentChapters(state)
  const latestWriting = Object.values(state.items).filter(entry => entry.kind === 'stage'
    && Array.isArray(entry.payload.sections)).at(-1)?.id
  const labels = { queued: '研究排队中', running: '研究进行中', completed: '研究完成', cancelled: '已停止',
    failed: `研究生成失败${state.reason ? '：' + state.reason.slice(0, 240) : ''}`, clarification: '等待补充研究范围' }
  return <section className="research-process" data-research-task={taskId} data-last-seq={state.lastSeq}>
    <strong role="status">{status && labels[status]}</strong>
    {state.resumed && <p>任务中断，已从检查点继续</p>}
    <button type="button" className="research-process__toggle" aria-expanded={open} onClick={() => {
      setManual(!open)
      writeFold(taskId, 'process', !open)
      if (!open && !active) onOpenHistory(taskId)
    }}>
      研究过程{!open && state.hasProcess && ` · ${rounds.length} 轮搜集 · 读取 ${totals.pages} 个网页 · 保存 ${totals.evidence} 条证据 · ${chapters.length} 章`}
    </button>
    {open && <>
      {!state.hasProcess && <p>{!notice && !active && ['completed', 'failed', 'cancelled'].includes(state.status)
        ? '该研究没有可显示的过程记录' : '正在读取研究过程…'}</p>}
      {roots.map(entry => <Item key={entry.id} state={state} item={entry} latestWriting={latestWriting} />)}
    </>}
  </section>
}
