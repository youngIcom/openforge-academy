import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, CheckCircle2, Clock, Search, X } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useLocale } from '../context/LocaleContext'
import { useProgress } from '../context/ProgressContext'
import { curriculum, getTrack, localizeLesson, localizeTrack } from '../lib/curriculum'

interface SearchModalProps {
  open: boolean
  onClose: () => void
}

export function SearchModal({ open, onClose }: SearchModalProps) {
  const [query, setQuery] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const navigate = useNavigate()
  const { getLessonProgress } = useProgress()
  const { locale, t } = useLocale()

  useEffect(() => {
    if (open) {
      setQuery('')
      setTimeout(() => inputRef.current?.focus(), 20)
    }
  }, [open])

  const results = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return curriculum.lessons.slice(0, 12)
    return curriculum.lessons
      .filter((lesson) => {
        const track = getTrack(lesson.trackId)
        const haystack = [
          lesson.title,
          lesson.titleId ?? '',
          lesson.excerpt,
          lesson.excerptId ?? '',
          lesson.sourcePath,
          track?.title ?? '',
          track?.titleId ?? '',
          ...lesson.headings.map((h) => h.title),
          ...(lesson.headingsId ?? []).map((h) => h.title),
        ]
          .join(' ')
          .toLowerCase()
        return haystack.includes(q)
      })
      .slice(0, 18)
  }, [query])

  if (!open) return null

  const openLesson = (slug: string) => {
    onClose()
    navigate(`/lesson/${slug}`)
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-3 pt-8 sm:px-4 sm:pt-20 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[82dvh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-academy-border bg-academy-surface shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-academy-border px-4 py-3">
          <Search className="h-5 w-5 text-slate-400" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') onClose()
              if (e.key === 'Enter' && results.length > 0) {
                openLesson(results[0].slug)
              }
            }}
            placeholder={t('search.placeholder', { total: curriculum.stats.totalLessons })}
            className="w-full bg-transparent text-sm text-white placeholder-slate-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-academy-card hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-[60vh] overflow-y-auto divide-y divide-academy-border/60">
          {results.length === 0 ? (
            <div className="px-6 py-10 text-center text-sm text-slate-400">
              {t('search.no_match', { query })}
            </div>
          ) : (
            results.map((rawLesson) => {
              const lesson = localizeLesson(rawLesson, locale)
              const rawTrack = getTrack(lesson.trackId)
              const track = rawTrack ? localizeTrack(rawTrack, locale) : undefined
              const progress = getLessonProgress(lesson.slug)
              return (
                <button
                  key={lesson.slug}
                  type="button"
                  onClick={() => openLesson(lesson.slug)}
                  className="flex w-full items-center justify-between gap-4 px-4 py-3 text-left hover:bg-academy-card/80 transition-colors"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-academy-accent">
                        {track?.title}
                      </span>
                      <span className="text-[11px] text-slate-500">•</span>
                      <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                        <Clock className="h-3 w-3" />
                        {lesson.readingMinutes}m
                      </span>
                    </div>
                    <p className="mt-0.5 truncate text-sm font-semibold text-white">
                      {lesson.title}
                    </p>
                    <p className="mt-0.5 truncate text-xs text-slate-400">
                      {lesson.excerpt}
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    {progress.status === 'completed' && (
                      <CheckCircle2 className="h-4 w-4 text-academy-mint" />
                    )}
                    <ArrowRight className="h-4 w-4 text-slate-500" />
                  </div>
                </button>
              )
            })
          )}
        </div>
      </div>
    </div>
  )
}
