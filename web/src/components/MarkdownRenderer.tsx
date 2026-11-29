import { useState, type ReactNode } from 'react'
import { Check, Copy } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import { Link } from 'react-router-dom'
import rehypeHighlight from 'rehype-highlight'
import rehypeKatex from 'rehype-katex'
import rehypeRaw from 'rehype-raw'
import rehypeSlug from 'rehype-slug'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'

interface MarkdownRendererProps {
  markdown: string
}

function extractNodeText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(extractNodeText).join('')
  if (node && typeof node === 'object' && 'props' in node) {
    return extractNodeText((node as { props?: { children?: ReactNode } }).props?.children)
  }
  return ''
}

function CodeBlock({
  children,
  className,
}: {
  children: ReactNode
  className?: string
}) {
  const [copied, setCopied] = useState(false)
  const langMatch = className?.match(/language-([\w-]+)/)
  const language = langMatch ? langMatch[1] : 'text'

  const handleCopy = async () => {
    const raw = extractNodeText(children)
    try {
      await navigator.clipboard.writeText(raw.replace(/\n$/, ''))
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      // Ignore clipboard failures
    }
  }

  return (
    <div className="my-5 overflow-hidden rounded-xl border border-academy-border bg-[#0b0f17]">
      <div className="flex items-center justify-between border-b border-academy-border bg-academy-surface px-3.5 py-1.5 text-xs text-slate-400">
        <span className="font-mono uppercase tracking-wider text-[11px]">{language}</span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium text-slate-300 hover:bg-academy-card hover:text-white transition-colors"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-academy-mint" />
              <span className="text-academy-mint">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="max-w-full overflow-x-auto p-3 sm:p-4 text-xs sm:text-[13px] leading-relaxed">
        <code className={className}>{children}</code>
      </pre>
    </div>
  )
}

function resolveAssetSrc(src?: string): string | undefined {
  if (!src) return src
  if (src.startsWith('content-assets/')) {
    const base = import.meta.env.BASE_URL || '/'
    const normalizedBase = base.endsWith('/') ? base : `${base}/`
    return `${normalizedBase}${src}`
  }
  return src
}

export function MarkdownRenderer({ markdown }: MarkdownRendererProps) {
  return (
    <div className="prose prose-invert max-w-none break-words [overflow-wrap:anywhere] prose-headings:scroll-mt-24 prose-headings:font-bold prose-headings:tracking-tight prose-h2:mt-10 prose-h2:border-b prose-h2:border-academy-border prose-h2:pb-2 prose-h2:text-lg sm:prose-h2:text-xl prose-h3:text-base sm:prose-h3:text-lg prose-p:text-slate-200 prose-p:leading-7 prose-a:break-words prose-a:text-sky-400 prose-a:no-underline hover:prose-a:underline prose-strong:text-white prose-code:break-words prose-code:rounded prose-code:bg-academy-card prose-code:px-1.5 prose-code:py-0.5 prose-code:text-[12.5px] sm:prose-code:text-[13px] prose-code:text-amber-200 prose-code:before:content-none prose-code:after:content-none prose-pre:bg-transparent prose-pre:p-0 prose-blockquote:border-l-academy-accent prose-blockquote:bg-academy-surface/60 prose-blockquote:py-1 prose-blockquote:px-4 prose-blockquote:rounded-r-lg prose-li:text-slate-200 prose-th:bg-academy-card prose-th:px-3 prose-th:py-2 prose-td:px-3 prose-td:py-2 prose-tr:border-academy-border">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeRaw, rehypeSlug, rehypeKatex, rehypeHighlight]}
        components={{
          pre({ children }) {
            const child = Array.isArray(children) ? children[0] : children
            if (child && typeof child === 'object' && 'props' in child) {
              const codeProps = (child as { props: { className?: string; children?: ReactNode } })
                .props
              return (
                <CodeBlock className={codeProps.className}>{codeProps.children}</CodeBlock>
              )
            }
            return <pre>{children}</pre>
          },
          a({ href, children, ...props }) {
            if (href && href.startsWith('/lesson/')) {
              return (
                <Link to={href} className="text-sky-400 hover:underline">
                  {children}
                </Link>
              )
            }
            if (href && href.startsWith('#')) {
              return (
                <a href={href} {...props}>
                  {children}
                </a>
              )
            }
            return (
              <a href={href} target="_blank" rel="noopener noreferrer" {...props}>
                {children}
              </a>
            )
          },
          img({ src, alt, ...props }) {
            return (
              <img
                src={resolveAssetSrc(src)}
                alt={alt ?? ''}
                loading="lazy"
                className="my-4 h-auto max-w-full float-none rounded-xl border border-academy-border bg-academy-surface"
                {...props}
              />
            )
          },
          table({ children, ...props }) {
            return (
              <div className="my-6 overflow-x-auto rounded-xl border border-academy-border">
                <table className="m-0 w-full text-sm" {...props}>
                  {children}
                </table>
              </div>
            )
          },
        }}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  )
}
