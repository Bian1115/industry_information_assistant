/** 密码作为字符串处理，保留前导零，不自动去除空格或截断输入。 */
export const NEW_PASSWORD_HINT = '密码必须为6位数字（0–9）'

export function isValidNewPassword(value: unknown): value is string {
  return typeof value === 'string' && value.length === 6 && /^[0-9]{6}$/.test(value)
}

export function validateNewPassword(_: unknown, value: unknown) {
  if (!value || isValidNewPassword(value)) return Promise.resolve()
  return Promise.reject(new Error(NEW_PASSWORD_HINT))
}
