export function sourceLink(value: unknown) {
  return typeof value === 'string' && /^https?:\/\//i.test(value) ? value : undefined
}
