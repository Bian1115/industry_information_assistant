import { evidenceWarning, type ResearchItem } from '../../研究过程状态'

import { sourceLink } from './来源链接'

export default function Evidence({ item }: { item: ResearchItem }) {
  const warning = evidenceWarning(item)
  const { quotes, source_url, source_title } = item.payload
  return <article className="research-evidence" data-item-id={item.id} data-item-status={item.status}>
    <p className="research-evidence__text">{item.text}</p>
    {warning && <small role="status">{warning}</small>}
    {item.status === 'completed' && Array.isArray(quotes) && quotes.length > 0 && <blockquote>
      <strong>原文</strong>
      {quotes.map((quote, index) => <p key={index}>{quote.text}</p>)}
      {sourceLink(source_url)
        ? <a href={sourceLink(source_url)} target="_blank" rel="noopener noreferrer">{source_title || source_url}</a>
        : source_title}
    </blockquote>}
  </article>
}
