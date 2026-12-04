import { authActions, authState } from '@/store/auth'
import { NEW_PASSWORD_HINT, validateNewPassword } from '@/utils/password'
import { Alert, Button, Form, Input } from 'antd'
import { isAxiosError } from 'axios'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useSnapshot } from 'valtio'
import './change-password.scss'

interface PasswordForm {
  old_password: string
  new_password: string
  confirm_password: string
}

export default function ChangePasswordPage() {
  const { user } = useSnapshot(authState)
  const [form] = Form.useForm<PasswordForm>()
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState<{ type: 'success' | 'error'; message: string } | null>(null)
  const pending = useRef(false)
  const mounted = useRef(true)
  const navigate = useNavigate()

  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false; form.resetFields() }
  }, [form])

  async function submit(values: PasswordForm) {
    if (pending.current) return
    pending.current = true
    setSubmitting(true)
    setResult(null)
    try {
      await authActions.changePassword({ old_password: values.old_password, new_password: values.new_password })
      if (!mounted.current) return
      form.resetFields()
      setResult({ type: 'success', message: '密码修改成功。本浏览器保持登录，其他浏览器和设备的旧登录已失效。' })
    } catch (error) {
      if (!mounted.current) return
      const status = isAxiosError(error) ? error.response?.status : undefined
      const detail = isAxiosError<{ detail?: string }>(error) ? error.response?.data?.detail : undefined
      if (status === 400 && detail === '旧密码错误') {
        form.setFields([{ name: 'old_password', errors: ['当前密码错误'] }])
      } else if (status === 400 && detail === '新密码不能与当前密码相同') {
        form.setFields([{ name: 'new_password', errors: [detail] }])
      } else if (status === 422) {
        form.setFields([{ name: 'new_password', errors: [NEW_PASSWORD_HINT] }])
      } else if (status !== 401) {
        setResult({ type: 'error', message: status === 403
          ? '请求未被允许，请刷新页面后重试。'
          : '未能确认修改结果，密码可能已修改。请重新登录确认，不要重复提交。' })
      }
    } finally {
      pending.current = false
      if (mounted.current) setSubmitting(false)
    }
  }

  return <main className="change-password-page">
    <section className="change-password-card" aria-labelledby="password-title">
      <h1 id="password-title">修改密码</h1>
      <p className="account-label">当前账号：<strong>{user?.username}</strong></p>
      <Alert type="info" showIcon message="修改成功后，本浏览器保持登录；其他浏览器和设备将在下一次请求时需要重新登录。" />
      {result && <div role={result.type === 'success' ? 'status' : 'alert'}>
        <Alert type={result.type} showIcon message={result.message} />
      </div>}
      <Form form={form} layout="vertical" onFinish={submit} disabled={submitting}
        onValuesChange={() => setResult(null)} requiredMark={false}>
        <Form.Item name="old_password" label="当前密码" rules={[{ required: true, message: '请输入当前密码' }]}>
          <Input.Password autoComplete="current-password" placeholder="请输入当前密码" size="large" />
        </Form.Item>
        <Form.Item name="new_password" label="新密码" dependencies={['old_password']}
          extra="固定6位数字（0–9），不能与当前密码相同。"
          rules={[
            { required: true, message: '请输入新密码' },
            { validator: validateNewPassword },
            ({ getFieldValue }) => ({ validator(_, value) {
              return value && value === getFieldValue('old_password')
                ? Promise.reject(new Error('新密码不能与当前密码相同')) : Promise.resolve()
            } }),
          ]}>
          <Input.Password autoComplete="new-password" inputMode="numeric" placeholder="请输入6位数字新密码" size="large" />
        </Form.Item>
        <Form.Item name="confirm_password" label="确认新密码" dependencies={['new_password']} rules={[
          { required: true, message: '请再次输入新密码' },
          ({ getFieldValue }) => ({ validator(_, value) {
            return !value || value === getFieldValue('new_password')
              ? Promise.resolve() : Promise.reject(new Error('两次输入的新密码不一致'))
          } }),
        ]}>
          <Input.Password autoComplete="new-password" inputMode="numeric" placeholder="请再次输入新密码" size="large" />
        </Form.Item>
        <div className="password-actions">
          <Button type="primary" htmlType="submit" loading={submitting} size="large">
            {submitting ? '修改中…' : '保存修改'}
          </Button>
          <Button htmlType="button" onClick={() => navigate('/chat')} size="large">返回聊天</Button>
        </div>
      </Form>
    </section>
  </main>
}
