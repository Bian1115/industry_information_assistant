/**
 * Copyright © 2026 深圳市深维智见教育科技有限公司 版权所有
 * 未经授权，禁止转售或仿制。
 */

import { authActions, authState } from '@/store/auth'
import { useEffect } from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { useSnapshot } from 'valtio'

interface AuthGuardProps {
  children: React.ReactNode
}

/**
 * 认证守卫组件
 *
 * 检查用户是否已登录，未登录则重定向到登录页面
 * 登录后会自动跳转回原来的页面
 */
export function AuthGuard({ children }: AuthGuardProps) {
  const { isLoggedIn, initialized, error } = useSnapshot(authState)
  const location = useLocation()

  useEffect(() => {
    if (!initialized) void authActions.restore()
  }, [initialized])

  if (!initialized) {
    return error
      ? <div role="alert">{error}<button onClick={() => void authActions.restore()}>重试</button></div>
      : <div role="status">正在确认登录状态…</div>
  }

  if (!isLoggedIn) {
    // 保存当前路径，登录后可以跳转回来
    return <Navigate to="/login" state={{ from: location }} replace />
  }

  return <>{children}</>
}
