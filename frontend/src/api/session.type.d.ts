/**
 * Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
 * 未经授权，禁止转售或仿制。
 */

declare namespace API {
  interface ChatItem {
    id: number
    role: import('@/configs').ChatRole
    type: import('@/configs').ChatType
    loading?: boolean
    error?: string
    content?: string
    think?: string
    /** 本轮对应的任务编号（task_id）；研究澄清等不建任务的消息为空 */
    runId?: string
    /** 本轮提问编号，提交后据此给用户消息回填任务编号 */
    turnId?: string
    researchStatus?: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'clarification'

    documents?: Document[]
    reference?: Reference[]
    image_results?: {
      images?: {
        title: string
        imageUrl: string
        thumbnailUrl: string
        source: string
        link: string
        googleUrl: string
      }[]
    }
    retryAttempt?: number
  }

  interface Document {
    document_id: string
    document_name: string
    preview: string
  }

  interface Reference {
    id: number
    title: string
    link: string
    content: string
    source: 'web' | 'knowledge'
  }
}
