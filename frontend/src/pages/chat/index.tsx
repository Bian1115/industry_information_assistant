/**
 * Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
 * 未经授权，禁止转售或仿制。
 */

import * as api from '@/api'
import { getResearchBundle, type Message, type ResearchBundle } from '@/api/session'
import ComPageLayout from '@/components/page-layout'
import ComSender from '@/components/sender'
import { ChatRole, ChatType } from '@/configs'
import { deviceActions, deviceState } from '@/store/device'
import { sessionState } from '@/store/session'
import { usePageTransport } from '@/utils'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import { proxy, useSnapshot } from 'valtio'
import { Select } from 'antd'
import GraphWorkbench from './component/graph-workbench'
import ChatMessage from './component/chat-message'
import './component/research-start.scss'
import styles from './index.module.scss'
import { createChatId, transportToChatEnter } from './shared'
import { isTerminal, subscribeTask, type TaskEnvelope, type TaskSubscription } from './任务订阅'
import { activeTask, initialSubscription, isActiveTask } from './任务订阅时机'
import { createResearchStore } from './研究过程仓库'
import { createWorkbenchRefresh, refreshOnEvent } from './工作台刷新'
import type { ConnectionNotice } from './component/研究过程/连接状态'

function scrollToBottom() {
  requestAnimationFrame(() => {
    const page = document.documentElement
    if (page.scrollHeight - page.scrollTop - page.clientHeight <= 200) window.scrollTo(0, page.scrollHeight)
  })
}

function appendMessages(messages: Message[]) {
  const answered = new Set(messages.filter(msg => msg.role === 'assistant' && msg.task_id).map(msg => msg.task_id))
  return messages.flatMap(msg => {
    if (msg.role === 'system') return []
    const item: API.ChatItem = {
      id: createChatId(),
      role: msg.role === 'user' ? ChatRole.User : ChatRole.Assistant,
      type: msg.task_type === 'research' ? ChatType.Deepsearch : ChatType.Normal,
      content: msg.content || '',
      think: msg.thinking,
      reference: msg.references_data?.references as API.Reference[] | undefined,
      runId: msg.task_id || undefined,
      turnId: msg.turn_id || undefined,
      researchStatus: msg.task_status || undefined,
    }
    if (item.role !== ChatRole.User || !item.runId || answered.has(item.runId)) return [item]
    return [item, { ...item, id: createChatId(), role: ChatRole.Assistant, content: '' }]
  })
}

function applyChatEvent(target: API.ChatItem, event: TaskEnvelope) {
  const payload = event.payload
  if (event.event_type === 'content_delta') {
    if (event.item_type === 'thinking') target.think = (target.think || '') + (payload.content || '')
    if (event.item_type === 'answer') target.content = (target.content || '') + (payload.content || '')
  } else if (event.event_type === 'task_completed') {
    target.content = String(payload.answer ?? target.content ?? '')
    target.think = String(payload.thinking ?? target.think ?? '')
    if (Array.isArray(payload.references)) target.reference = payload.references
  } else if (event.event_type === 'task_failed') {
    if (payload.error_code === 'cancelled') target.content ||= '已停止生成'
    else target.error = String(payload.reason || '任务执行失败').slice(0, 240)
  }
}

export default function Index() {
  const { id } = useParams()
  return id ? <Conversation key={id} sessionId={id} /> : null
}

function Conversation({ sessionId }: { sessionId: string }) {
  const { data: ctx } = usePageTransport(transportToChatEnter)
  const [chat] = useState(() => proxy({ list: [] as API.ChatItem[] }))
  const { list } = useSnapshot(chat) as { list: API.ChatItem[] }
  const [store] = useState(createResearchStore)
  const [selected, setSelected] = useState<string | null>(null)
  const [bundle, setBundle] = useState<ResearchBundle | null>(null)
  const [bundleError, setBundleError] = useState('')
  const [refreshing, setRefreshing] = useState(false)
  const [resolvedQueries, setResolvedQueries] = useState<Record<string, string>>({})
  const [notices, setNotices] = useState<Record<string, ConnectionNotice>>({})
  const mounted = useRef(false)
  const hasSentInitialMessage = useRef(false)
  const loadingHistory = useRef(true)
  const subscriptions = useRef(new Map<string, TaskSubscription>())
  const cursors = useRef(new Map<string, { seq: number; attempt: number }>())
  const historical = useRef(new Map<string, API.ChatItem>())
  const historicalInFlight = useRef<string | null>(null)
  const recovered = useRef(new Set<string>())
  const unavailable = useRef(new Set<string>())
  const workbench = useRef<{ taskId: string; refresh: ReturnType<typeof createWorkbenchRefresh<ResearchBundle>> } | undefined>(undefined)
  const loading = list.some(item => item.role === ChatRole.Assistant && (item.loading || isActiveTask(item)))

  useEffect(() => {
    deviceActions.setChatting(loading)
    return () => deviceActions.setChatting(false)
  }, [loading])

  useEffect(() => {
    mounted.current = true
    const active = subscriptions.current
    const queue = historical.current
    const positions = cursors.current
    const completed = recovered.current
    const disconnected = unavailable.current
    return () => {
      mounted.current = false
      for (const sub of active.values()) sub.close()
      active.clear()
      queue.clear()
      historicalInFlight.current = null
      positions.clear()
      completed.clear()
      disconnected.clear()
      store.clear()
    }
  }, [store])

  const connect = useCallback(function openTask(target: API.ChatItem, mode: 'active' | 'history', manual = false) {
    const taskId = target.runId
    if (!taskId || subscriptions.current.has(taskId) || !mounted.current) return
    const research = target.type === ChatType.Deepsearch
    if (mode === 'history') {
      if (recovered.current.has(taskId) || (!manual && unavailable.current.has(taskId))) return
      if (historicalInFlight.current) {
        historical.current.set(taskId, target)
        return
      }
      historicalInFlight.current = taskId
    }
    const cursor = cursors.current.get(taskId) || { seq: 0, attempt: 0 }
    setNotices(previous => ({ ...previous, [taskId]: 'loading' }))
    let retryNotice = false
    const subscription = subscribeTask({
      sessionId, taskId, afterSeq: cursor.seq,
      onConnection: connection => {
        if (!mounted.current || subscriptions.current.get(taskId) !== subscription) return
        setNotices(previous => ({ ...previous, [taskId]: connection === 'reconnecting' ? connection : undefined }))
      },
      onEvent: event => {
        if (!mounted.current || subscriptions.current.get(taskId) !== subscription) return
        cursor.seq = event.seq
        cursors.current.set(taskId, cursor)
        if (research) {
          store.apply(event)
          if (workbench.current?.taskId === taskId && refreshOnEvent(event)) workbench.current.refresh.request()
        } else {
          if (event.attempt > cursor.attempt) {
            retryNotice = cursor.attempt > 0 || event.attempt > 1
            if (retryNotice) {
              target.content = ''
              target.think = ''
              target.reference = undefined
              target.error = undefined
            }
            cursor.attempt = event.attempt
          }
          target.retryAttempt = retryNotice && !isTerminal(event) ? cursor.attempt : undefined
          applyChatEvent(target, event)
        }
        if (isTerminal(event)) {
          target.researchStatus = event.event_type === 'task_completed' ? 'completed'
            : event.payload.error_code === 'cancelled' ? 'cancelled' : 'failed'
          target.loading = false
        }
        if (mode === 'active' && !research) scrollToBottom()
      },
      onEnd: reason => {
        if (!mounted.current || subscriptions.current.get(taskId) !== subscription) return
        subscriptions.current.delete(taskId)
        if (reason === 'terminal') recovered.current.add(taskId)
        if (reason === 'idle' || reason === 'login' || reason === 'unavailable') unavailable.current.add(taskId)
        setNotices(previous => ({ ...previous, [taskId]: reason === 'terminal' || reason === 'closed' ? undefined : reason }))
        if (mode === 'history') {
          historicalInFlight.current = null
          const next = historical.current.entries().next()
          if (!next.done) {
            historical.current.delete(next.value[0])
            openTask(next.value[1], 'history', true)
          }
        }
      },
    })
    subscriptions.current.set(taskId, subscription)
  }, [sessionId, store])

  const openHistory = useCallback((taskId: string) => {
    const target = chat.list.find(item => item.role === ChatRole.Assistant && item.runId === taskId)
    if (target && !isActiveTask(target)) connect(target, 'history')
  }, [chat, connect])

  const reconnect = useCallback((taskId: string) => {
    const target = chat.list.find(item => item.role === ChatRole.Assistant && item.runId === taskId)
    if (target) connect(target, isActiveTask(target) ? 'active' : 'history', true)
  }, [chat, connect])

  const handleStop = useCallback(async () => {
    const item = activeTask(chat.list)
    if (!item?.runId) return
    try {
      await api.session.cancelTask(sessionId, item.runId)
      if (!subscriptions.current.has(item.runId)) connect(item, 'active', true)
    } catch (error) {
      console.error('[任务] 取消请求失败', error)
    }
  }, [chat, sessionId, connect])

  const sendChat = useCallback(async (target: API.ChatItem, message: string, turnId: string) => {
    target.loading = true
    const research = target.type === ChatType.Deepsearch
    try {
      const kbIds = deviceState.selectedKbIds
      const sources = deviceState.searchModes
      const { data } = await api.session.submitTask(sessionId, research
        ? { turn_id: turnId, task_type: 'research', input: { query: message } }
        : { turn_id: turnId, task_type: 'chat', input: {
            question: message, search_web: sources.includes('web'), search_knowledge: sources.includes('local'),
            ...(kbIds.length ? { kb_ids: [...kbIds] } : {}),
          } })
      if (!mounted.current) return
      if (data.kind === 'clarification') {
        const { data: saved } = await api.session.getSession(sessionId)
        if (!mounted.current) return
        target.type = ChatType.Normal
        target.researchStatus = 'clarification'
        target.content = saved.messages.find(item => item.id === data.message_id)?.content
          || '请刷新页面查看研究澄清问题。'
        return
      }
      target.runId = data.task_id
      target.researchStatus = data.status
      const question = chat.list.find(item => item.role === ChatRole.User && item.turnId === turnId)
      if (question) question.runId = data.task_id
      if (research) setSelected(data.task_id)
      connect(target, isActiveTask(target) ? 'active' : 'history')
    } catch (error) {
      if (mounted.current) {
        target.researchStatus = 'failed'
        target.error = error instanceof Error ? error.message : '请求失败'
      }
    } finally {
      target.loading = false
    }
  }, [chat, sessionId, connect])

  const send = useCallback(async (message: string) => {
    if (loadingHistory.current || !message.trim() || activeTask(chat.list) || chat.list.some(item => item.loading)) return
    const turnId = crypto.randomUUID()
    chat.list.push({ id: createChatId(), role: ChatRole.User, type: ChatType.Normal, content: message, turnId })
    chat.list.push({
      id: createChatId(), role: ChatRole.Assistant, turnId,
      type: deviceState.executionMode === 'research' ? ChatType.Deepsearch : ChatType.Normal,
      content: '',
    })
    scrollToBottom()
    await sendChat(chat.list[chat.list.length - 1], message, turnId)
  }, [chat, sendChat])

  const initial = ctx?.data?.sessionId === sessionId ? ctx.data : undefined
  const connectRef = useRef(connect)
  connectRef.current = connect
  useEffect(() => {
    let current = true
    function populateMessages(messages: Message[]) {
      if (!current) return
      chat.list = appendMessages(messages)
      loadingHistory.current = false
      const latestResearch = [...chat.list].reverse().find(item => item.role === ChatRole.Assistant
        && item.type === ChatType.Deepsearch && item.runId)
      setSelected(latestResearch?.runId || null)
      for (const item of chat.list) {
        const mode = initialSubscription(item)
        if (mode) connectRef.current(item, mode)
      }
    }
    if (initial?.message) {
      loadingHistory.current = false
    } else {
      const cached = sessionState.currentSession
      // 保存态取当前后端响应，重新打开会话时也能确认任务是否仍在排队或运行。
      if (cached?.id === sessionId && cached.messages?.length) chat.list = appendMessages(cached.messages)
      void api.session.getSession(sessionId).then(({ data }) => populateMessages(data.messages)).catch(error => {
        if (!current) return
        loadingHistory.current = false
        if (cached?.id === sessionId) populateMessages(cached.messages || [])
        console.error('[会话] 无法读取消息', error)
      })
    }
    return () => { current = false }
  }, [chat, sessionId, initial?.message])

  useEffect(() => {
    if (!initial?.message || hasSentInitialMessage.current) return
    hasSentInitialMessage.current = true
    if (initial.executionMode) deviceActions.setExecutionMode(initial.executionMode)
    void send(initial.message)
  }, [initial, send])

  useEffect(() => {
    setBundle(null)
    setBundleError('')
    setRefreshing(false)
    if (!selected) return
    const refresh = createWorkbenchRefresh(
      () => getResearchBundle(sessionId, selected),
      value => {
        setBundle({ ...value, fetched_at: new Date().toISOString() })
        setBundleError('')
        const query = value.graph_state?.resolved_query
        if (query) setResolvedQueries(previous => ({ ...previous, [selected]: query }))
      },
      () => setBundleError('资料读取失败'),
      setRefreshing,
    )
    workbench.current = { taskId: selected, refresh }
    refresh.request()
    return () => { refresh.close(); workbench.current = undefined }
  }, [sessionId, selected])

  const versions = list.filter(item => item.role === ChatRole.Assistant && item.type === ChatType.Deepsearch && item.runId)
  const version = versions.find(item => item.runId === selected)
  const question = (taskId?: string) => list.find(item => item.role === ChatRole.User && item.runId === taskId)?.content || ''
  const activeBundle = workbench.current?.taskId === selected ? bundle : null

  return (
    <ComPageLayout sender={<ComSender loading={loading} onSend={send} onStop={handleStop} />} wideRight={Boolean(version)}
      right={version && <div>
        {versions.length > 1 && <Select aria-label="研究版本" value={selected} style={{ width: '100%' }}
          onChange={setSelected} options={versions.map(item => ({
            value: item.runId, label: resolvedQueries[item.runId!] || question(item.runId),
          }))} />}
        <GraphWorkbench key={version.runId} item={version} store={store} bundle={activeBundle} sessionId={sessionId}
          title={question(version.runId)} error={activeBundle || workbench.current?.taskId === selected ? bundleError : ''}
          refreshing={refreshing} onRefresh={() => workbench.current?.refresh.request()} />
      </div>}
    >
      <div className="research-conversation-header"><strong>AI DeepResearch · 研究对话</strong><span>继续追问、补充范围或调整报告要求</span></div>
      <div className={styles['chat-page']}>
        <ChatMessage list={list} resolvedQueries={resolvedQueries} activeRunId={selected}
          store={store} notices={notices} onOpenHistory={openHistory} onReconnect={reconnect} />
      </div>
    </ComPageLayout>
  )
}
