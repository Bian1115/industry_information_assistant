/** Cookie 由浏览器发送；页面不读取、不保存登录凭证。 */
import { authActions } from '@/store/auth'
import { IRequestPlugin } from './plugin'

const requestGenerations = new WeakMap<object, number>()

export const authPlugin: IRequestPlugin = {
  preinstall(instance) {
    instance.interceptors.request.use((config) => {
      config.withCredentials = true
      requestGenerations.set(config, authActions.getGeneration())
      return config
    })
  },
  install(instance) {
    instance.interceptors.response.use(
      (response) => response,
      (error) => {
        if (error.response?.status === 401
          && !['/auth/login', '/auth/register'].includes(error.config?.url)) {
          authActions.handleUnauthorized(
            requestGenerations.get(error.config), error.config?.url === '/auth/change-password',
          )
        }
        return Promise.reject(error)
      },
    )
  },
}
