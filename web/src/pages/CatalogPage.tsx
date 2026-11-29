import { useMemo, useState } from 'react'
import {
  ArrowRight,
  Award,
  Bookmark,
  CheckCircle2,
  Circle,
  Clock,
  Filter,
  FlaskConical,
  Search,
} from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { useLocale } from '../context/LocaleContext'
import { useProgress } from '../context/ProgressContext'
import { hasGradedLab } from '../data/interactiveLabs'
import {
  curriculum,
  getCourseTracks,
  localizeCourse,
  localizeLesson,
  localizeTrack,
} from '../lib/curriculum'
import { DIFFICULTY_STYLES, TRACK_ACCENTS, TRACK_ICONS } from '../lib/trackTheme'
import type { Difficulty } from '../types/curriculum'

interface CatalogPageProps {
  bookmarksOnly?: boolean
}

type StatusFilter = 'all' | 'in_progress' | 'completed' | 'bookmarked'

export function CatalogPage({ bookmarksOnly = false }: CatalogPageProps) {
  const [searchParams, setSearchParams] = useSearchParams()
  const selectedCourse = searchParams.get('course') || 'all'
  const selectedTrack = searchParams.get('track') || 'all'
  const [difficultyFilter, setDifficultyFilter] = useState<Difficulty | 'all'>('all')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>(
    bookmarksOnly ? 'bookmarked' : 'all'
  )
  const [query, setQuery] = useState('')

  const { getLessonProgress, toggleBookmark } = useProgress()
  const { locale, t } = useLocale()

  const activeStatusFilter = bookmarksOnly ? 'bookmarked' : statusFilter
  const availableTracks =
    selectedCourse === 'all' ? curriculum.tracks : getCourseTracks(selectedCourse)

  const filteredByTrack = useMemo(() => {
    const q = query.trim().toLowerCase()

    return curriculum.tracks
      .filter((track) => selectedCourse === 'all' || track.courseId === selectedCourse)
      .filter((track) => selectedTrack === 'all' || track.id === selectedTrack)
      .map((track) => {
        const lessons = curriculum.lessons.filter((lesson) => {
          if (lesson.trackId !== track.id) return false
          if (difficultyFilter !== 'all' && lesson.difficulty !== difficultyFilter) {
            return false
          }

          const progress = getLessonProgress(lesson.slug)
          if (activeStatusFilter === 'completed' && progress.status !== 'completed') {
            return false
          }
          if (activeStatusFilter === 'in_progress' && progress.status !== 'in_progress') {
            return false
          }
          if (activeStatusFilter === 'bookmarked' && !progress.bookmarked) {
            return false
          }

          if (q) {
            const text = [
              lesson.title,
              lesson.titleId ?? '',
              lesson.excerpt,
              lesson.excerptId ?? '',
              lesson.sourcePath,
              ...lesson.headings.map((h) => h.title),
              ...(lesson.headingsId ?? []).map((h) => h.title),
            ]
              .join(' ')
              .toLowerCase()
            if (!text.includes(q)) return false
          }
          return true
        })

        return { track, lessons }
      })
      .filter((group) => group.lessons.length > 0)
  }, [selectedCourse, selectedTrack, difficultyFilter, activeStatusFilter, query, getLessonProgress])

  const totalMatching = filteredByTrack.reduce((acc, g) => acc + g.lessons.length, 0)

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-8 sm:px-6 space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-white sm:text-3xl">
            {bookmarksOnly ? t('catalog.bookmarks_title') : t('catalog.title')}
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            {bookmarksOnly
              ? t('catalog.bookmarks_desc')
              : t('catalog.desc', {
                  lessons: curriculum.stats.totalLessons,
                  tracks: curriculum.stats.totalTracks,
                })}
          </p>
        </div>
        <span className="text-xs font-medium text-slate-400">
          {t('catalog.showing', {
            count: totalMatching,
            plural: totalMatching === 1 ? '' : 's',
          })}
        </span>
      </div>

      {/* Filters */}
      <div className="rounded-2xl border border-academy-border bg-academy-surface p-3.5 sm:p-4 space-y-3">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-[1fr_auto_auto_auto]">
          <div className="relative min-w-0 sm:col-span-2 lg:col-span-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t('catalog.search_placeholder')}
              className="w-full min-w-0 rounded-xl border border-academy-border bg-academy-bg py-2 pl-9 pr-3 text-sm text-white placeholder-slate-500 focus:border-academy-accent focus:outline-none"
            />
          </div>

          <select
            value={selectedCourse}
            onChange={(e) => {
              const val = e.target.value
              if (val === 'all') searchParams.delete('course')
              else searchParams.set('course', val)
              searchParams.delete('track')
              setSearchParams(searchParams)
            }}
            className="w-full min-w-0 max-w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-slate-200 focus:border-academy-accent focus:outline-none"
          >
            <option value="all">{t('catalog.all_courses')}</option>
            {curriculum.courses.map((rawCo) => {
              const co = localizeCourse(rawCo, locale)
              return (
                <option key={co.id} value={co.id}>
                  {co.title}
                </option>
              )
            })}
          </select>

          <div className="flex min-w-0 items-center gap-2">
            <Filter className="h-4 w-4 text-slate-400 shrink-0" />
            <select
              value={selectedTrack}
              onChange={(e) => {
                const val = e.target.value
                if (val === 'all') searchParams.delete('track')
                else searchParams.set('track', val)
                setSearchParams(searchParams)
              }}
              className="w-full min-w-0 max-w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-slate-200 focus:border-academy-accent focus:outline-none"
            >
              <option value="all">{t('catalog.all_tracks')}</option>
              {availableTracks.map((rawTr) => {
                const tr = localizeTrack(rawTr, locale)
                return (
                  <option key={tr.id} value={tr.id}>
                    Track {tr.order}: {tr.title}
                  </option>
                )
              })}
            </select>
          </div>

          <select
            value={difficultyFilter}
            onChange={(e) => setDifficultyFilter(e.target.value as Difficulty | 'all')}
            className="w-full min-w-0 max-w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-slate-200 focus:border-academy-accent focus:outline-none sm:col-span-2 lg:col-span-1"
          >
            <option value="all">{t('catalog.all_levels')}</option>
            <option value="Beginner">{t('catalog.level_beginner')}</option>
            <option value="Intermediate">{t('catalog.level_intermediate')}</option>
            <option value="Advanced">{t('catalog.level_advanced')}</option>
          </select>
        </div>

        {!bookmarksOnly && (
          <div className="flex flex-wrap gap-2">
            {(
              [
                ['all', t('catalog.filter_all')],
                ['in_progress', t('catalog.filter_in_progress')],
                ['completed', t('catalog.filter_completed')],
                ['bookmarked', t('catalog.filter_bookmarked')],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                onClick={() => setStatusFilter(value as StatusFilter)}
                className={`rounded-lg px-3 py-1 text-xs font-semibold transition-colors ${
                  statusFilter === value
                    ? 'bg-academy-accent text-slate-950'
                    : 'bg-academy-bg text-slate-300 border border-academy-border hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Track Sections */}
      {filteredByTrack.length === 0 ? (
        <div className="rounded-2xl border border-academy-border bg-academy-surface px-6 py-12 text-center space-y-3">
          <p className="text-sm text-slate-300">
            {bookmarksOnly
              ? t('catalog.no_bookmarks')
              : t('catalog.no_match')}
          </p>
          <Link
            to="/catalog"
            onClick={() => {
              setQuery('')
              setDifficultyFilter('all')
              setStatusFilter('all')
            }}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-academy-accent hover:underline"
          >
            {t('catalog.explore_all')}
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      ) : (
        <div className="space-y-8">
          {filteredByTrack.map(({ track: rawTrack, lessons }) => {
            const track = localizeTrack(rawTrack, locale)
            const Icon = TRACK_ICONS[track.icon] ?? TRACK_ICONS.BookOpen
            const accent = TRACK_ACCENTS[track.accentColor] ?? TRACK_ACCENTS.sky

            return (
              <section key={track.id} className="space-y-3">
                <div className="flex items-center gap-3">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold ${accent.badge}`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    Track {track.order}
                  </span>
                  <h2 className="text-lg font-bold text-white">{track.title}</h2>
                </div>

                <div className="grid gap-3 md:grid-cols-2">
                  {lessons.map((rawLesson) => {
                    const lesson = localizeLesson(rawLesson, locale)
                    const progress = getLessonProgress(lesson.slug)
                    const isCompleted = progress.status === 'completed'
                    const isInProgress = progress.status === 'in_progress'

                    return (
                      <div
                        key={lesson.slug}
                        className="group flex flex-col justify-between rounded-xl border border-academy-border bg-academy-surface p-4 hover:border-slate-500 transition-colors"
                      >
                        <div className="space-y-2">
                          <div className="flex items-start justify-between gap-2">
                            <Link
                              to={`/lesson/${lesson.slug}`}
                              className="flex items-start gap-2.5 min-w-0"
                            >
                              {isCompleted ? (
                                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-academy-mint" />
                              ) : isInProgress ? (
                                <Circle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400 fill-amber-400/20" />
                              ) : (
                                <Circle className="mt-0.5 h-4 w-4 shrink-0 text-slate-600" />
                              )}
                              <h3 className="text-sm font-bold text-white group-hover:text-academy-accent transition-colors">
                                {lesson.title}
                              </h3>
                            </Link>

                            <button
                              type="button"
                              onClick={() => toggleBookmark(lesson.slug)}
                              title={progress.bookmarked ? 'Remove bookmark' : 'Bookmark lesson'}
                              className="shrink-0 rounded-lg p-1 text-slate-400 hover:bg-academy-card hover:text-amber-300"
                            >
                              <Bookmark
                                className={`h-4 w-4 ${
                                  progress.bookmarked ? 'fill-amber-400 text-amber-400' : ''
                                }`}
                              />
                            </button>
                          </div>

                          <p className="line-clamp-2 pl-6 text-xs text-slate-400 leading-relaxed">
                            {lesson.excerpt}
                          </p>
                        </div>

                        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 pl-6 text-[11px] text-slate-400">
                          <div className="flex flex-wrap items-center gap-2">
                            <span
                              className={`rounded border px-1.5 py-0.5 font-medium ${DIFFICULTY_STYLES[lesson.difficulty]}`}
                            >
                              {lesson.difficulty}
                            </span>
                            <span className="inline-flex items-center gap-1">
                              <Clock className="h-3 w-3" />
                              {lesson.readingMinutes}m
                            </span>
                            {lesson.headings.length > 0 && (
                              <span>
                                {t('catalog.sections_count', {
                                  done: progress.completedSections.length,
                                  total: lesson.headings.length,
                                })}
                              </span>
                            )}
                            {hasGradedLab(lesson.slug) && (
                              <span
                                className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-medium ${
                                  progress.labCompleted
                                    ? 'border-academy-mint/40 bg-academy-mint/15 text-academy-mint'
                                    : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                                }`}
                              >
                                <FlaskConical className="h-3 w-3" />
                                {progress.labCompleted ? t('catalog.lab_passed') : t('catalog.python_lab')}
                              </span>
                            )}
                            {progress.quizScore !== null && (
                              <span className="inline-flex items-center gap-1 rounded border border-indigo-500/30 bg-indigo-500/15 px-1.5 py-0.5 font-medium text-indigo-300">
                                <Award className="h-3 w-3" />
                                {t('catalog.quiz_score', { score: progress.quizScore })}
                              </span>
                            )}
                            {lesson.hasIdTranslation && (
                              <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-semibold text-cyan-300">
                                🇮🇩 {t('badge.id_ready')}
                              </span>
                            )}
                          </div>

                          <Link
                            to={`/lesson/${lesson.slug}`}
                            className="inline-flex items-center gap-1 font-semibold text-sky-400 hover:underline"
                          >
                            {isCompleted
                              ? t('catalog.action_review')
                              : isInProgress
                                ? t('catalog.action_continue')
                                : t('catalog.action_start')}
                            <ArrowRight className="h-3 w-3" />
                          </Link>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </section>
            )
          })}
        </div>
      )}
    </div>
  )
}
