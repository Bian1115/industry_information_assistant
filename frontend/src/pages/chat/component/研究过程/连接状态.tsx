import { Alert, Button } from 'antd'

export type ConnectionNotice = 'loading' | 'reconnecting' | 'idle' | 'login' | 'unavailable' | undefined

export default function ConnectionStatus({ notice, reconnect }: { notice: ConnectionNotice; reconnect: () => void }) {
  if (!notice || notice === 'loading') return null
  const messages = {
    reconnecting: '连接中断，正在重连…', idle: '连接已断开',
    login: '登录已过期，请重新登录', unavailable: '研究记录不存在或已删除',
  }
  return <Alert type="warning" showIcon message={messages[notice]}
    action={notice === 'idle' && <Button size="small" onClick={reconnect}>重新连接</Button>} />
}
