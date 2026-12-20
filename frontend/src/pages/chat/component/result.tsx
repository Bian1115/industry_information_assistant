/**
 * Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
 * 未经授权，禁止转售或仿制。
 */

import IconImage from '@/assets/chat/image.svg'
import IconSource from '@/assets/chat/source.svg'
import IconThink from '@/assets/chat/think.svg'
import Markdown from '@/components/markdown'
import host from '@/configs/data/host'
import classNames from 'classnames'
import { TokenizerAndRendererExtension } from 'marked'
import { useMemo } from 'react'
import { ChatType } from '@/configs'
import type { ResearchStore } from '../研究过程仓库'
import ResearchProcess from './研究过程/研究过程'
import { useResearch } from '../使用研究过程'
import ConnectionStatus, { type ConnectionNotice } from './研究过程/连接状态'
import styles from './result.module.scss'
import Section from './section'

function findHost(url: string) {
  return host.find((o) => {
    try {
      const _url = new URL(url)
      const hostname = _url.hostname
      if (hostname === o.url) return true
      if (hostname.replace(/^www\./, '') === o.url.replace(/^www\./, ''))
        return true
      if (
        hostname.split('.').length >= 2 &&
        hostname.replace(/^.+?\.(.+)$/, '$1') === o.url.replace(/^www\./, '')
      )
        return true

      return false
    } catch (err) {
      console.error(err)
      return false
    }
  })
}

const Sources = (props: { item: API.ChatItem }) => {
  const { item } = props

  const source = useMemo(() => {
    return {
      web: item.reference
        ?.filter((item) => item.source === 'web')
        .map((item) => ({
          ...item,
          hostname: findHost(item.link)?.name,
        })),
      knowledge: item.reference
        ?.filter((item) => item.source === 'knowledge')
        .map((item) => ({
          ...item,
          hostname: findHost(item.link)?.name,
        })),
    }
  }, [item])

  return (
    <>
      {source.knowledge?.length ? (
        <Section title="相关知识库来源" icon={IconSource} defaultOpen>
          <div className={styles['chat-message-result__source']}>
            {source.knowledge?.map((item, index) => {
              // 截断标题，保留合理长度
              const displayTitle = item.title && item.title !== '来源' && !item.title.startsWith('来源 ')
                ? (item.title.length > 40 ? item.title.slice(0, 40) + '...' : item.title)
                : (item.content ? (item.content.slice(0, 40) + '...') : (item.hostname || '知识库来源'))
              // 确保链接有效
              const validLink = item.link && item.link.startsWith('http') ? item.link : undefined
              return (
                <div
                  key={`knowledge-${index}-${item.id}`}
                  className={styles.item}
                  onClick={() => validLink && window.open(validLink, '_blank')}
                  style={{ cursor: validLink ? 'pointer' : 'default' }}
                >
                  <div className={styles.header}>
                    <div className={styles.id}>[{item.id}]</div>
                    <div className={styles.title}>{displayTitle}</div>
                  </div>
                  <div className={styles.sourceUrl}>{item.hostname || '知识库'}</div>
                </div>
              )
            })}
          </div>
        </Section>
      ) : null}

      {source.web?.length ? (
        <Section title="相关网络来源" icon={IconSource} defaultOpen>
          <div className={styles['chat-message-result__source']}>
            {source.web?.map((item, index) => {
              // 从链接中提取域名作为备用
              let domainName = ''
              try {
                if (item.link) {
                  const url = new URL(item.link)
                  domainName = url.hostname.replace(/^www\./, '')
                }
              } catch {
                domainName = item.link || ''
              }
              // 截断标题，保留合理长度
              const displayTitle = item.title && item.title !== '来源' && !item.title.startsWith('来源 ')
                ? (item.title.length > 40 ? item.title.slice(0, 40) + '...' : item.title)
                : (item.content ? (item.content.slice(0, 40) + '...') : (domainName || '网络来源'))
              // 确保链接有效
              const validLink = item.link && item.link.startsWith('http') ? item.link : undefined
              return (
                <div
                  key={`web-${index}-${item.id}`}
                  className={styles.item}
                  onClick={() => validLink && window.open(validLink, '_blank')}
                  style={{ cursor: validLink ? 'pointer' : 'default' }}
                >
                  <div className={styles.header}>
                    <div className={styles.id}>[{item.id}]</div>
                    <div className={styles.title}>{displayTitle}</div>
                  </div>
                  <div className={styles.sourceUrl}>{domainName || '未知来源'}</div>
                </div>
              )
            })}
          </div>
        </Section>
      ) : null}
    </>
  )
}

const 图像 = (props: { item: API.ChatItem }) => {
  const { item } = props

  return (
    <Section title="图像" icon={IconImage} defaultOpen>
      <div className={styles['chat-message-result__images']}>
        {item.image_results?.images?.map((item, index) => (
          <div
            className={styles.item}
            key={index}
            onClick={() => window.open(item.link, '_blank')}
          >
            <div className={styles.box}>
              <img className={styles.cover} src={item.thumbnailUrl} />
            </div>
          </div>
        ))}
      </div>
    </Section>
  )
}

export function Result({ item, store, notice, onOpenHistory, onReconnect }: {
  item: API.ChatItem; store: ResearchStore; notice: ConnectionNotice
  onOpenHistory: (taskId: string) => void; onReconnect: (taskId: string) => void
}) {
  const state = useResearch(store, item.type === ChatType.Deepsearch ? item.runId || '' : '')
  const research = item.type === ChatType.Deepsearch && item.runId
  const report = research ? state.finalReport ?? item.content : item.content
  const references = research ? state.references ?? item.reference : item.reference

  /* markdown */
  const extensions = useMemo<TokenizerAndRendererExtension[]>(
    () => [
      {
        name: 'reference',
        level: 'inline',
        start(src) {
          return src.match(/##\d+\$\$/)?.index
        },
        tokenizer(src) {
          const match = /^##(\d+?)\$\$/.exec(src)
          if (match) {
            const [raw, index] = match
            return {
              type: 'reference',
              raw,
              index: this.lexer.inlineTokens(index),
              tokens: [],
            }
          }
        },
        renderer(token) {
          const index = this.parser.parseInline(token.index)
          const id = Number(index) + 1
          const target = references?.find((item) => item.id === id)
          return `<a class="refrence-token" href="${target?.link || 'javascript: void 0'}" target="${target?.link ? '_blank' : '_self'}">[${Number(index) + 1}]</a>`
        },
      },
    ],
    [references],
  )

  return (
    <div className={styles['chat-message-result']}>
      {item.runId && <ConnectionStatus notice={notice} reconnect={() => onReconnect(item.runId!)} />}
      {item.retryAttempt && <p>任务重试中（第 {item.retryAttempt} 次）</p>}
      {item.error && <p role="alert">{item.error}</p>}
      {research && <ResearchProcess key={item.runId} state={state} item={item} notice={notice} onOpenHistory={onOpenHistory} />}
      {(!research || report) && <Section title={research ? "最终报告" : "智能回答"} icon={IconThink} defaultOpen>
        {item.think ? (
          <Markdown
            className={classNames(
              styles['chat-message-result__think'],
              styles['chat-message-result__md'],
            )}
            value={item.think}
            extensions={extensions}
          />
        ) : null}

        <Markdown
          className={styles['chat-message-result__md']}
          value={report}
          extensions={extensions}
        />
      </Section>}

      {references?.length && !item.loading ? <Sources item={{ ...item, reference: references }} /> : null}

      {item.image_results?.images?.length && !item.loading ? (
        <图像 item={item} />
      ) : null}
    </div>
  )
}
