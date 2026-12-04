/** 登录身份由后端 Cookie 验证；前端内存只保存用于展示的用户资料。 */
import { proxy } from 'valtio'
import { changePassword as changePasswordRequest, getCurrentUser, logout as logoutRequest, UserInfo } from '@/api/auth'
import { deviceActions } from './device'
import { sessionActions } from './session'

// 清除旧版落在浏览器存储中的凭证，不读取或沿用它们。
localStorage.removeItem('auth')

export const authState = proxy<{
  user: UserInfo | null
  isLoggedIn: boolean
  initialized: boolean
  error: string | null
  notice: string | null
}>({ user: null, isLoggedIn: false, initialized: false, error: null, notice: null })

let generation = 0
let restoring: Promise<void> | null = null
let credentialChange: { generation: number; unauthorized: boolean } | null = null

function resetPrivateState() {
  sessionActions.reset()
  deviceActions.clearSelectedKbs()
  deviceActions.setChatting(false)
}

export const authActions = {
  getGeneration() {
    return generation
  },

  login(user: UserInfo) {
    generation++
    resetPrivateState()
    authState.user = user
    authState.isLoggedIn = true
    authState.initialized = true
    authState.error = null
    authState.notice = null
  },

  clear(notice: string | null = null) {
    generation++
    resetPrivateState()
    authState.user = null
    authState.isLoggedIn = false
    authState.initialized = true
    authState.error = null
    authState.notice = notice
  },

  handleUnauthorized(requestGeneration: number | undefined, isPasswordChange: boolean) {
    if (requestGeneration !== generation) return
    if (credentialChange?.generation === generation && !isPasswordChange) {
      // 改密响应尚未到达时，旧 Cookie 的普通请求可能已收到 401；先等待改密结果。
      credentialChange.unauthorized = true
      return
    }
    authActions.clear('登录已失效，请重新登录')
  },

  async changePassword(params: { old_password: string; new_password: string }) {
    if (credentialChange) throw new Error('正在修改密码，请勿重复提交')
    const transition = { generation, unauthorized: false }
    credentialChange = transition
    try {
      const response = await changePasswordRequest(params)
      if (generation !== transition.generation) throw new Error('登录状态已变更，请重新确认')
      // 新 Cookie 已由浏览器保存。只推进请求代次，不清除当前账号的会话数据。
      generation++
      authState.notice = null
      return response
    } catch (error) {
      if (generation === transition.generation && transition.unauthorized) {
        authActions.clear('登录已失效，请重新登录')
      }
      throw error
    } finally {
      if (credentialChange === transition) credentialChange = null
    }
  },

  async logout() {
    // 服务端删除 Cookie 成功后再退出界面；失败时不能假装退出成功。
    await logoutRequest()
    authActions.clear()
  },

  restore() {
    if (restoring) return restoring
    const current = generation
    authState.error = null
    restoring = (async () => {
      try {
        const { data } = await getCurrentUser()
        if (current !== generation) return
        authState.user = data
        authState.isLoggedIn = true
        authState.initialized = true
      } catch {
        if (current !== generation) return // 401 已由请求插件清理，或用户已切换账号。
        authState.error = '无法确认登录状态，请重试'
      } finally {
        restoring = null
      }
    })()
    return restoring
  },

  updateUser(user: Partial<UserInfo>) {
    if (authState.user) Object.assign(authState.user, user)
  },
}
