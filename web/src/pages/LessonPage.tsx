import { useEffect, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Award,
  Bookmark,
  CheckCircle2,
  CheckSquare,
  ChevronLeft,
  ChevronRight,
  Clock,
  ExternalLink,
  FlaskConical,
  HelpCircle,
  ListChecks,
  Maximize2,
  Minimize2,
  PanelLeftClose,
  PanelLeftOpen,
  Square,
  X,
} from 'lucide-react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { MarkdownRenderer } from '../components/MarkdownRenderer'
import { PythonLabPanel } from '../components/PythonLabPanel'
import { QuizPanel } from '../components/QuizPanel'
import { useLocale } from '../context/LocaleContext'
import { useProgress } from '../context/ProgressContext'
import { hasGradedLab } from '../data/interactiveLabs'
import {
  fetchLessonContent,
  getLessonSummary,
  getTrack,
  getTrackLessons,
  curriculum,
  localizeLesson,
  localizeTrack,
} from '../lib/curriculum'
import { DIFFICULTY_STYLES, TRACK_ACCENTS, TRACK_ICONS } from '../lib/trackTheme'
import type { LessonContent } from '../types/curriculum'

type WorkspaceTab = 'checkpoints' | 'lab' | 'quiz'
type MobileView = 'lesson' | WorkspaceTab

export function LessonPage() {
  const { slug = 'overview' } = useParams<{ slug: string }>()
  const location = useLocation()
  const navigate = useNavigate()
  const { locale, t } = useLocale()

  const rawSummary = getLessonSummary(slug)
  const summary = rawSummary ? localizeLesson(rawSummary, locale) : undefined
  const rawTrack = summary ? getTrack(summary.trackId) : undefined
  const track = rawTrack ? localizeTrack(rawTrack, locale) : undefined
  const trackLessons = summary
    ? getTrackLessons(summary.trackId).map((l) => localizeLesson(l, locale))
    : []
  const rawPrevLesson = summary?.prevSlug ? getLessonSummary(summary.prevSlug) : undefined
  const prevLesson = rawPrevLesson ? localizeLesson(rawPrevLesson, locale) : undefined
  const rawNextLesson = summary?.nextSlug ? getLessonSummary(summary.nextSlug) : undefined
  const nextLesson = rawNextLesson ? localizeLesson(rawNextLesson, locale) : undefined

  const {
    getLessonProgress,
    recordVisit,
    toggleSection,
    markLessonComplete,
    markLessonIncomplete,
    toggleBookmark,
  } = useProgress()

  const [content, setContent] = useState<LessonContent | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [wideWorkspace, setWideWorkspace] = useState(false)
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(() =>
    hasGradedLab(slug) ? 'lab' : 'checkpoints'
  )
  const [mobileView, setMobileView] = useState<MobileView>('lesson')
  const [mobileSyllabusOpen, setMobileSyllabusOpen] = useState(false)

  const progress = getLessonProgress(slug)
  const gradedLab = hasGradedLab(slug)

  useEffect(() => {
    setActiveTab(hasGradedLab(slug) ? 'lab' : 'checkpoints')
    setMobileView('lesson')
    setMobileSyllabusOpen(false)
  }, [slug])

  useEffect(() => {
    if (!summary) {
      setLoading(false)
      setError(`Lesson "${slug}" was not found in the curriculum.`)
      return
    }

    let cancelled = false
    setLoading(true)
    setError(null)
    recordVisit(slug)

    fetchLessonContent(slug, locale)
      .then((data) => {
        if (cancelled) return
        setContent(data)
        setLoading(false)
      })
      .catch((err: Error) => {
        if (cancelled) return
        setError(err.message)
        setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [slug, locale, rawSummary, recordVisit])

  useEffect(() => {
    if (loading || !content) return
    if (location.hash) {
      const targetId = decodeURIComponent(location.hash.slice(1))
      const el = document.getElementById(targetId)
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' })
        return
      }
    }
    window.scrollTo({ top: 0 })
  }, [loading, content, location.hash, slug])

  if (!summary) {
    return (
      <div className="mx-auto max-w-2xl px-4 py-16 text-center space-y-4">
        <h1 className="text-2xl font-bold text-white">{t('lesson.not_found')}</h1>
        <p className="text-sm text-slate-400">
          {error || t('lesson.not_found_desc')}
        </p>
        <Link
          to="/catalog"
          className="inline-flex items-center gap-2 rounded-xl bg-academy-accent px-4 py-2 text-sm font-bold text-slate-950"
        >
          <ArrowLeft className="h-4 w-4" />
          {t('lesson.back_catalog')}
        </Link>
      </div>
    )
  }

  const TrackIcon = track ? (TRACK_ICONS[track.icon] ?? TRACK_ICONS.BookOpen) : TRACK_ICONS.BookOpen
  const accent = track ? (TRACK_ACCENTS[track.accentColor] ?? TRACK_ACCENTS.sky) : TRACK_ACCENTS.sky
  const headings = content?.headings ?? summary.headings
  const allHeadingIds = headings.map((h) => h.id)
  const completedSectionsCount = headings.filter((h) =>
    progress.completedSections.includes(h.id)
  ).length
  const sectionPercent =
    headings.length > 0
      ? Math.round((completedSectionsCount / headings.length) * 100)
      : progress.status === 'completed'
        ? 100
        : 0

  const handleCompleteAndNext = () => {
    markLessonComplete(slug, allHeadingIds)
    if (nextLesson) {
      navigate(`/lesson/${nextLesson.slug}`)
    }
  }

  const renderWorkspaceBody = (tab: WorkspaceTab) => {
    if (tab === 'lab') {
      return (
        <PythonLabPanel
          slug={slug}
          lessonTitle={summary.title}
          trackId={summary.trackId}
        />
      )
    }

    if (tab === 'quiz') {
      return <QuizPanel slug={slug} trackId={summary.trackId} />
    }

    return (
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-300">
            <ListChecks className="h-4 w-4 text-academy-mint" />
            {t('lesson.checkpoints_title')}
          </div>
          <span className="text-xs font-semibold text-academy-mint">{sectionPercent}%</span>
        </div>

        <div className="h-1.5 w-full overflow-hidden rounded-full bg-academy-bg">
          <div
            className="h-full rounded-full bg-academy-mint transition-all duration-300"
            style={{ width: `${sectionPercent}%` }}
          />
        </div>

        {headings.length === 0 ? (
          <p className="text-xs text-slate-400">
            {t('lesson.checkpoints_empty')}
          </p>
        ) : (
          <div className="space-y-1.5">
            {headings.map((h) => {
              const checked = progress.completedSections.includes(h.id)
              return (
                <div
                  key={h.id}
                  className={`flex items-start gap-2 rounded-lg border px-2.5 py-2 text-xs transition-colors ${
                    checked
                      ? 'border-academy-mint/30 bg-academy-mint/10 text-slate-100'
                      : 'border-academy-border bg-academy-bg/60 text-slate-300 hover:border-slate-500'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => toggleSection(slug, h.id, headings.length)}
                    className="mt-0.5 shrink-0 text-academy-mint hover:scale-110 transition-transform"
                    aria-label={`Toggle checkpoint ${h.title}`}
                  >
                    {checked ? (
                      <CheckSquare className="h-4 w-4 text-academy-mint" />
                    ) : (
                      <Square className="h-4 w-4 text-slate-500" />
                    )}
                  </button>
                  <a
                    href={`#${h.id}`}
                    onClick={() => setMobileView('lesson')}
                    className="leading-snug hover:text-academy-accent transition-colors"
                  >
                    {h.title}
                  </a>
                </div>
              )
            })}
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="flex min-h-[calc(100vh-3.5rem)] flex-col">
      {/* Mobile/Tablet Sticky View Switcher */}
      <div className="sticky top-[93px] md:top-14 z-20 flex lg:hidden items-center justify-between gap-2 border-b border-academy-border bg-academy-surface/95 px-3 py-2 backdrop-blur">
        <div className="flex items-center gap-1 overflow-x-auto">
          {(
            [
              ['lesson', t('lesson.tab_lesson')],
              ['lab', gradedLab ? t('lesson.tab_lab') : t('lesson.tab_scratchpad')],
              ['quiz', t('lesson.tab_quiz')],
              ['checkpoints', t('lesson.tab_checkpoints')],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setMobileView(key)}
              className={`shrink-0 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                mobileView === key
                  ? 'bg-academy-accent text-slate-950'
                  : 'bg-academy-bg text-slate-300 border border-academy-border'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setMobileSyllabusOpen(true)}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-academy-border bg-academy-bg px-2.5 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500"
          aria-label={t('lesson.syllabus')}
        >
          <PanelLeftOpen className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">{t('lesson.syllabus')}</span>
        </button>
      </div>

      {/* Mobile/Tablet Slide-Over Syllabus Drawer */}
      {mobileSyllabusOpen && (
        <div
          className="fixed inset-0 z-50 flex bg-black/70 backdrop-blur-sm xl:hidden"
          onClick={() => setMobileSyllabusOpen(false)}
        >
          <aside
            className="flex h-full w-80 max-w-[85vw] flex-col border-r border-academy-border bg-academy-surface shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-academy-border px-4 py-3">
              <div className="min-w-0">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  {t('lesson.track_syllabus', { num: track?.order ?? '' })}
                </p>
                <p className="truncate text-sm font-bold text-white">{track?.title}</p>
              </div>
              <button
                type="button"
                onClick={() => setMobileSyllabusOpen(false)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-academy-card hover:text-white"
                aria-label="Close syllabus"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-2 space-y-1">
              {trackLessons.map((item, idx) => {
                const itemProgress = getLessonProgress(item.slug)
                const isActive = item.slug === slug
                return (
                  <Link
                    key={item.slug}
                    to={`/lesson/${item.slug}`}
                    onClick={() => setMobileSyllabusOpen(false)}
                    className={`flex items-start gap-2.5 rounded-xl px-3 py-2.5 text-xs transition-colors ${
                      isActive
                        ? 'bg-academy-card text-white border border-academy-border font-semibold'
                        : 'text-slate-300 hover:bg-academy-card/50 hover:text-white'
                    }`}
                  >
                    {itemProgress.status === 'completed' ? (
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-academy-mint" />
                    ) : (
                      <span className="mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full border border-slate-600 text-[9px] text-slate-400">
                        {idx + 1}
                      </span>
                    )}
                    <span className="leading-snug">{item.title}</span>
                  </Link>
                )
              })}
            </div>
          </aside>
        </div>
      )}

      <div className="mx-auto flex w-full max-w-[1600px] flex-1">
        {/* Left Collapsible Syllabus Sidebar */}
        {sidebarOpen && (
          <aside className="hidden xl:flex w-64 shrink-0 flex-col border-r border-academy-border bg-academy-surface/60">
            <div className="flex items-center justify-between border-b border-academy-border px-4 py-3">
              <div className="min-w-0">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  {t('lesson.track_syllabus', { num: track?.order ?? '' })}
                </p>
                <p className="truncate text-sm font-bold text-white">{track?.title}</p>
              </div>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                title="Collapse syllabus"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-academy-card hover:text-white"
              >
                <PanelLeftClose className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-2 space-y-1">
              {trackLessons.map((item, idx) => {
                const itemProgress = getLessonProgress(item.slug)
                const isActive = item.slug === slug
                return (
                  <Link
                    key={item.slug}
                    to={`/lesson/${item.slug}`}
                    className={`flex items-start gap-2.5 rounded-xl px-3 py-2 text-xs transition-colors ${
                      isActive
                        ? 'bg-academy-card text-white border border-academy-border font-semibold'
                        : 'text-slate-300 hover:bg-academy-card/50 hover:text-white'
                    }`}
                  >
                    {itemProgress.status === 'completed' ? (
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-academy-mint" />
                    ) : (
                      <span className="mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full border border-slate-600 text-[9px] text-slate-400">
                        {idx + 1}
                      </span>
                    )}
                    <span className="leading-snug">{item.title}</span>
                  </Link>
                )
              })}
            </div>
          </aside>
        )}

        {/* Center Lesson Content */}
        <main
          className={`min-w-0 flex-1 px-4 py-6 sm:px-8 ${
            mobileView === 'lesson' ? 'block' : 'hidden lg:block'
          }`}
        >
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-academy-border pb-4">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <button
                type="button"
                onClick={() => setMobileSyllabusOpen(true)}
                className="hidden lg:inline-flex xl:hidden items-center gap-1.5 rounded-lg border border-academy-border bg-academy-surface px-2.5 py-1 text-slate-300 hover:text-white"
              >
                <PanelLeftOpen className="h-3.5 w-3.5" />
                {t('lesson.syllabus')}
              </button>
              {!sidebarOpen && (
                <button
                  type="button"
                  onClick={() => setSidebarOpen(true)}
                  className="hidden xl:inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-surface px-2.5 py-1 text-slate-300 hover:text-white"
                >
                  <PanelLeftOpen className="h-3.5 w-3.5" />
                  {t('lesson.syllabus')}
                </button>
              )}
              {track && (
                <Link
                  to={`/catalog?track=${track.id}`}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-semibold ${accent.badge}`}
                >
                  <TrackIcon className="h-3.5 w-3.5" />
                  {track.title}
                </Link>
              )}
              <span
                className={`rounded-lg border px-2 py-1 font-medium ${DIFFICULTY_STYLES[summary.difficulty]}`}
              >
                {summary.difficulty}
              </span>
              <span className="inline-flex items-center gap-1 text-slate-400">
                <Clock className="h-3.5 w-3.5" />
                {t('hero.min_read', { min: summary.readingMinutes })}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <a
                href={summary.sourceUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-lg border border-academy-border bg-academy-surface px-2.5 py-1.5 text-xs text-slate-300 hover:border-slate-500 hover:text-white"
                title={t('lesson.source_link')}
              >
                <span className="hidden sm:inline font-mono">{summary.sourcePath}</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
              <button
                type="button"
                onClick={() => toggleBookmark(slug)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  progress.bookmarked
                    ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                    : 'border-academy-border bg-academy-surface text-slate-300 hover:text-white'
                }`}
              >
                <Bookmark
                  className={`h-3.5 w-3.5 ${progress.bookmarked ? 'fill-amber-300' : ''}`}
                />
                <span>{progress.bookmarked ? t('lesson.saved') : t('lesson.save')}</span>
              </button>
            </div>
          </div>

          <h1 className="mb-6 text-2xl font-extrabold tracking-tight text-white sm:text-3xl">
            {summary.title}
          </h1>

          {locale === 'id' && !summary.hasIdTranslation && (
            <div className="mb-6 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
              {t('lesson.id_fallback_notice')}
            </div>
          )}

          {loading ? (
            <div className="space-y-4 animate-pulse">
              <div className="h-4 w-3/4 rounded bg-academy-card" />
              <div className="h-4 w-full rounded bg-academy-card" />
              <div className="h-4 w-5/6 rounded bg-academy-card" />
              <div className="h-40 w-full rounded-xl bg-academy-card" />
            </div>
          ) : error ? (
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-5 text-sm text-rose-200">
              {error}
            </div>
          ) : content ? (
            <MarkdownRenderer markdown={content.markdown} />
          ) : null}
        </main>

        {/* Mobile/Tablet Interactive Pane */}
        {mobileView !== 'lesson' && (
          <div className="flex-1 p-4 lg:hidden">{renderWorkspaceBody(mobileView)}</div>
        )}

        {/* Right Split-Screen Interactive Workspace (Desktop) */}
        <aside
          className={`hidden lg:flex shrink-0 flex-col border-l border-academy-border bg-academy-surface/50 transition-all ${
            wideWorkspace ? 'w-[50%] max-w-[760px]' : 'w-[430px] xl:w-[470px]'
          }`}
        >
          <div className="sticky top-14 flex h-[calc(100vh-7rem)] flex-col">
            <div className="flex items-center justify-between gap-2 border-b border-academy-border px-3 py-2.5 bg-academy-surface">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setActiveTab('lab')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                    activeTab === 'lab'
                      ? 'bg-academy-card text-academy-accent border border-academy-border'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <FlaskConical className="h-3.5 w-3.5" />
                  <span>{gradedLab ? t('lesson.tab_lab').replace(' ★', '') : t('lesson.tab_scratchpad')}</span>
                  {progress.labCompleted && (
                    <CheckCircle2 className="h-3 w-3 text-academy-mint" />
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => setActiveTab('quiz')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                    activeTab === 'quiz'
                      ? 'bg-academy-card text-sky-300 border border-academy-border'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <HelpCircle className="h-3.5 w-3.5" />
                  <span>{t('lesson.tab_quiz')}</span>
                  {progress.quizScore !== null && progress.quizScore >= 70 && (
                    <Award className="h-3 w-3 text-academy-mint" />
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => setActiveTab('checkpoints')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                    activeTab === 'checkpoints'
                      ? 'bg-academy-card text-academy-mint border border-academy-border'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <ListChecks className="h-3.5 w-3.5" />
                  <span>{t('lesson.steps')}</span>
                  <span className="text-[10px] opacity-80">{sectionPercent}%</span>
                </button>
              </div>

              <button
                type="button"
                onClick={() => setWideWorkspace((w) => !w)}
                title={wideWorkspace ? 'Compact workspace' : 'Expand split pane'}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-academy-card hover:text-white"
              >
                {wideWorkspace ? (
                  <Minimize2 className="h-3.5 w-3.5" />
                ) : (
                  <Maximize2 className="h-3.5 w-3.5" />
                )}
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4">{renderWorkspaceBody(activeTab)}</div>
          </div>
        </aside>
      </div>

      {/* Bottom Sticky Lesson Navigation Bar */}
      <footer className="sticky bottom-0 z-30 border-t border-academy-border bg-academy-surface/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-2 px-3 py-2.5 sm:gap-3 sm:px-6 sm:py-3">
          <div>
            {prevLesson ? (
              <Link
                to={`/lesson/${prevLesson.slug}`}
                className="inline-flex items-center gap-1.5 rounded-xl border border-academy-border bg-academy-bg px-3.5 py-2 text-xs font-semibold text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
              >
                <ChevronLeft className="h-4 w-4" />
                <span className="hidden sm:inline max-w-[180px] truncate">{prevLesson.title}</span>
                <span className="sm:hidden">{t('lesson.prev')}</span>
              </Link>
            ) : (
              <Link
                to="/catalog"
                className="inline-flex items-center gap-1.5 rounded-xl border border-academy-border bg-academy-bg px-3.5 py-2 text-xs font-semibold text-slate-300 hover:text-white"
              >
                <ChevronLeft className="h-4 w-4" />
                {t('nav.catalog')}
              </Link>
            )}
          </div>

          <div className="hidden md:flex items-center gap-3 text-xs text-slate-400">
            <span>
              {t('lesson.meta', { order: summary.order, total: curriculum.stats.totalLessons })}
              {headings.length > 0 && ` • ${completedSectionsCount}/${headings.length} checkpoints`}
            </span>
          </div>

          <div className="flex items-center gap-2">
            {progress.status === 'completed' ? (
              <>
                <button
                  type="button"
                  onClick={() => markLessonIncomplete(slug)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-academy-mint/40 bg-academy-mint/15 px-3.5 py-2 text-xs font-semibold text-academy-mint hover:bg-academy-mint/25"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  {t('lesson.completed')}
                </button>
                {nextLesson && (
                  <Link
                    to={`/lesson/${nextLesson.slug}`}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-academy-accent px-4 py-2 text-xs font-bold text-slate-950 hover:bg-yellow-300 transition-colors"
                  >
                    <span>{t('lesson.next')}</span>
                    <ChevronRight className="h-4 w-4" />
                  </Link>
                )}
              </>
            ) : (
              <button
                type="button"
                onClick={handleCompleteAndNext}
                className="inline-flex items-center gap-1.5 rounded-xl bg-academy-accent px-4 py-2 text-xs font-bold text-slate-950 hover:bg-yellow-300 transition-colors"
              >
                <span>{nextLesson ? t('lesson.complete_and_next') : t('lesson.mark_complete')}</span>
                <ArrowRight className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </footer>
    </div>
  )
}
