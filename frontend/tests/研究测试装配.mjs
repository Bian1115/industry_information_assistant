import { build } from 'esbuild'
import { fileURLToPath } from 'node:url'

export async function importResearchModule(file) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(`../src/pages/chat/${file}`, import.meta.url))],
    bundle: true, write: false, format: 'esm', platform: 'node',
    external: ['react'],
    plugins: [{ name: '测试任务链接', setup(builder) {
      builder.onResolve({ filter: /^@\/api\/session$/ }, () => ({ path: '会话', namespace: '测试' }))
      builder.onLoad({ filter: /.*/, namespace: '测试' }, () => ({
        contents: 'export function taskStreamUrl(s,t,a=0) {return "/api/sessions/"+s+"/tasks/"+t+"/stream"+(a?"?after_seq="+a:"")}',
      }))
      builder.onResolve({ filter: /^react$/ }, () => ({ path: 'React', namespace: 'React替身' }))
      builder.onLoad({ filter: /^React$/, namespace: 'React替身' }, () => ({ contents: 'export function useState() {}' }))
    } }],
  })
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`)
}

export const event = (seq, event_type, item_type, item_id, parent_item_id, payload = {}, task_id = 't', attempt = 1) =>
  ({ task_id, seq, intent_id: String(seq), event_type, item_type, item_id, parent_item_id, payload, attempt, created_at: '' })
