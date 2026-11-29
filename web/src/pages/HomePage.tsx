import { useEffect, useState } from 'react'
import {
  ArrowRight,
  Award,
  Bookmark,
  BookOpen,
  CheckCircle2,
  Clock,
  Cloud,
  Flame,
  FlaskConical,
  HardDrive,
  Play,
  Sparkles,
} from 'lucide-react'
import { Link, useLocation } from 'react-router-dom'
import { CommunityFeedbackSection } from '../components/CommunityFeedbackSection'
import { useAuth } from '../context/AuthContext'
import { useLocale } from '../context/LocaleContext'
import { useProgress } from '../context/ProgressContext'
import { CURATED_LABS } from '../data/interactiveLabs'
import {
  curriculum,
  getCourse,
  getCourseTracks,
  getLessonSummary,
  getTrackLessons,
  localizeCourse,
  localizeLesson,
  localizeTrack,
} from '../lib/curriculum'
import { TRACK_ACCENTS, TRACK_ICONS } from '../lib/trackTheme'

interface HomePageProps {
  onOpenAuth: () => void
}

export function HomePage({ onOpenAuth }: HomePageProps) {
  const { user } = useAuth()
  const {
    lessons,
    lastVisitedSlug,
    completedCount,
    bookmarkCount,
    labsCompletedCount,
    quizzesPassedCount,
    completionPercent,
    streak,
    getTrackStats,
    syncState,
  } = useProgress()
  const { locale, t } = useLocale()
  const location = useLocation()
  const [selectedCourseId, setSelectedCourseId] = useState<string>('all')
  const totalGradedLabs = Object.keys(CURATED_LABS).length

  useEffect(() => {
    if (location.hash === '#community-feedback') {
      const el = document.getElementById('community-feedback')
      if (el) {
        setTimeout(() => el.scrollIntoView({ behavior: 'smooth', block: 'start' }), 80)
      }
    }
  }, [location.hash])

  const visibleTracks =
    selectedCourseId === 'all' ? curriculum.tracks : getCourseTracks(selectedCourseId)

  const rawResumeLesson =
    (lastVisitedSlug ? getLessonSummary(lastVisitedSlug) : undefined) ??
    curriculum.lessons[0]
  const resumeLesson = localizeLesson(rawResumeLesson, locale)

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-8 sm:px-6 space-y-10">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl border border-academy-border bg-gradient-to-br from-academy-surface via-academy-card to-[#131b2e] p-6 sm:p-10">
        <div className="grid gap-8 lg:grid-cols-[1.4fr_1fr] lg:items-center">
          <div className="space-y-5">
            <div className="inline-flex items-center gap-2 rounded-full border border-academy-accent/30 bg-academy-accent/10 px-3 py-1 text-xs font-semibold text-academy-accent">
              <Sparkles className="h-3.5 w-3.5" />
              <span>{t('hero.badge')}</span>
            </div>

            <h1 className="text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
              {t('hero.title')}
            </h1>

            <p className="max-w-2xl text-sm sm:text-base text-slate-300 leading-relaxed">
              {t('hero.desc', {
                modules: curriculum.stats.totalTracks,
                lessons: curriculum.stats.totalLessons,
              })}
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                to={`/lesson/${resumeLesson.slug}`}
                className="inline-flex items-center gap-2 rounded-xl bg-academy-accent px-5 py-3 text-sm font-bold text-slate-950 hover:bg-yellow-300 transition-colors"
              >
                <Play className="h-4 w-4 fill-slate-950" />
                {lastVisitedSlug ? t('hero.resume_learning') : t('hero.start_first')}
              </Link>
              <Link
                to="/catalog"
                className="inline-flex items-center gap-2 rounded-xl border border-academy-border bg-academy-surface px-5 py-3 text-sm font-semibold text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
              >
                {t('hero.browse_catalog')}
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>

          {/* Resume Card */}
          <div className="rounded-2xl border border-academy-border bg-academy-bg/80 p-5 space-y-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="font-semibold uppercase tracking-wider text-academy-mint">
                {lastVisitedSlug ? t('hero.up_next') : t('hero.recommended_start')}
              </span>
              <span className="inline-flex items-center gap-1">
                <Clock className="h-3.5 w-3.5" />
                {t('hero.min_read', { min: resumeLesson.readingMinutes })}
              </span>
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">{resumeLesson.title}</h2>
              <p className="mt-1.5 line-clamp-2 text-xs text-slate-400 leading-relaxed">
                {resumeLesson.excerpt}
              </p>
            </div>
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">{t('hero.overall_progress')}</span>
                <span className="font-bold text-white">{completionPercent}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-academy-card">
                <div
                  className="h-full rounded-full bg-academy-mint transition-all duration-500"
                  style={{ width: `${completionPercent}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Stats Bar */}
      <section className="grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{t('stats.lessons_done')}</span>
            <CheckCircle2 className="h-4 w-4 text-academy-mint" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">
            {completedCount}{' '}
            <span className="text-sm font-medium text-slate-400">
              / {curriculum.stats.totalLessons}
            </span>
          </p>
        </div>

        <div className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{t('stats.labs_passed')}</span>
            <FlaskConical className="h-4 w-4 text-academy-accent" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">
            {labsCompletedCount}{' '}
            <span className="text-sm font-medium text-slate-400">/ {totalGradedLabs}</span>
          </p>
        </div>

        <div className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{t('stats.quizzes_passed')}</span>
            <Award className="h-4 w-4 text-indigo-400" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">{quizzesPassedCount}</p>
        </div>

        <div className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{t('stats.study_streak')}</span>
            <Flame className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">
            {streak.currentStreak}{' '}
            <span className="text-sm font-medium text-slate-400">
              {t('stats.streak_days')}
            </span>
          </p>
        </div>

        <Link
          to="/bookmarks"
          className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5 hover:border-slate-500 transition-colors"
        >
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{t('stats.bookmarks')}</span>
            <Bookmark className="h-4 w-4 text-sky-400" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">{bookmarkCount}</p>
        </Link>

        <button
          type="button"
          onClick={() => {
            if (!user) onOpenAuth()
          }}
          className="text-left rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5 hover:border-slate-500 transition-colors"
        >
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{t('stats.progress_storage')}</span>
            {user ? (
              <Cloud className="h-4 w-4 text-academy-mint" />
            ) : (
              <HardDrive className="h-4 w-4 text-amber-300" />
            )}
          </div>
          <p className="mt-2 text-base font-bold text-white">
            {user
              ? syncState === 'synced'
                ? t('stats.status_synced')
                : syncState === 'syncing'
                  ? t('stats.status_syncing')
                  : t('stats.status_fallback')
              : t('stats.status_local')}
          </p>
          <p className="mt-0.5 text-xs text-slate-400">
            {user ? t('stats.synced_desc') : t('stats.local_desc')}
          </p>
        </button>
      </section>

      {/* Courses Grid */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-xl font-bold text-white">{t('courses.section_title')}</h2>
            <p className="text-sm text-slate-400">{t('courses.section_desc')}</p>
          </div>
          {selectedCourseId !== 'all' && (
            <button
              type="button"
              onClick={() => setSelectedCourseId('all')}
              className="rounded-lg border border-academy-border bg-academy-surface px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500"
            >
              {t('courses.all_courses')}
            </button>
          )}
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {curriculum.courses.map((rawCourse) => {
            const course = localizeCourse(rawCourse, locale)
            const courseLessons = curriculum.lessons.filter((l) => l.courseId === course.id)
            const completedInCourse = courseLessons.filter(
              (l) => lessons[l.slug]?.status === 'completed'
            ).length
            const coursePercent =
              course.lessonCount > 0
                ? Math.round((completedInCourse / course.lessonCount) * 100)
                : 0
            const isSelected = selectedCourseId === course.id

            return (
              <div
                key={course.id}
                className={`flex flex-col justify-between rounded-2xl border p-5 transition-colors ${
                  isSelected
                    ? 'border-academy-accent bg-academy-card'
                    : 'border-academy-border bg-academy-surface hover:border-slate-500'
                }`}
              >
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 rounded-lg border border-academy-accent/30 bg-academy-accent/10 px-2.5 py-1 text-xs font-semibold text-academy-accent">
                      <BookOpen className="h-3.5 w-3.5" />
                      {t(`course.${course.id}.level`) || course.level}
                    </span>
                    <span className="text-xs text-slate-400">
                      {t('courses.meta', {
                        tracks: course.trackCount,
                        plural: course.trackCount === 1 ? '' : 's',
                        lessons: course.lessonCount,
                        minutes: course.totalMinutes,
                      })}
                    </span>
                  </div>

                  <h3 className="text-lg font-bold text-white">
                    {t(`course.${course.id}.title`) || course.title}
                  </h3>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    {t(`course.${course.id}.subtitle`) || course.subtitle}
                  </p>
                  <p className="text-[11px] text-slate-500">{course.attribution}</p>
                </div>

                <div className="mt-4 space-y-3">
                  <div className="space-y-1">
                    <div className="flex justify-between text-xs text-slate-400">
                      <span>
                        {t('track.completed_meta', {
                          completed: completedInCourse,
                          total: course.lessonCount,
                        })}
                      </span>
                      <span className="font-semibold text-slate-200">{coursePercent}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-academy-bg">
                      <div
                        className="h-full rounded-full bg-academy-accent transition-all duration-500"
                        style={{ width: `${coursePercent}%` }}
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between pt-1">
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedCourseId((prev) => (prev === course.id ? 'all' : course.id))
                      }
                      className="text-xs font-semibold text-slate-300 hover:text-white"
                    >
                      {isSelected ? t('courses.all_courses') : t('courses.explore_course')}
                    </button>
                    <Link
                      to={`/catalog?course=${course.id}`}
                      className="inline-flex items-center gap-1 text-xs font-semibold text-academy-accent hover:underline"
                    >
                      {t('courses.open_catalog')}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Link>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      </section>

      {/* Tracks Grid */}
      <section className="space-y-4">
        <div className="flex items-end justify-between">
          <div>
            <h2 className="text-xl font-bold text-white">
              {selectedCourseId === 'all'
                ? t('track_section.title')
                : (() => {
                    const c = getCourse(selectedCourseId)
                    return c ? localizeCourse(c, locale).title : t('track_section.title')
                  })()}
            </h2>
            <p className="text-sm text-slate-400">
              {t('track_section.desc')}
            </p>
          </div>
          <Link
            to="/catalog"
            className="text-xs font-semibold text-academy-accent hover:underline"
          >
            {t('track_section.view_all', { total: curriculum.stats.totalLessons })}
          </Link>
        </div>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {visibleTracks.map((rawTrack) => {
            const track = localizeTrack(rawTrack, locale)
            const Icon = TRACK_ICONS[track.icon] ?? TRACK_ICONS.BookOpen
            const accent = TRACK_ACCENTS[track.accentColor] ?? TRACK_ACCENTS.sky
            const stats = getTrackStats(track.id)
            const firstLesson = getTrackLessons(track.id)[0]
            const rawCourse = getCourse(track.courseId)
            const course = rawCourse ? localizeCourse(rawCourse, locale) : undefined

            return (
              <div
                key={track.id}
                className={`flex flex-col justify-between rounded-2xl border border-academy-border bg-academy-surface p-5 transition-colors ${accent.border}`}
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold ${accent.badge}`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {t('track.track_num', { num: track.order })}
                    </span>
                    <span className="text-xs text-slate-400">
                      {t('track.lessons_meta', {
                        count: track.lessonCount,
                        plural: track.lessonCount === 1 ? '' : 's',
                        minutes: track.totalMinutes,
                      })}
                    </span>
                  </div>

                  <div>
                    {selectedCourseId === 'all' && course && (
                      <p className="text-[11px] font-medium text-slate-500 mb-0.5">
                        {t(`course.${course.id}.title`) || course.title}
                      </p>
                    )}
                    <h3 className="text-lg font-bold text-white">
                      {t(`track.${track.id}.title`) || track.title}
                    </h3>
                    <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                      {t(`track.${track.id}.subtitle`) || track.subtitle}
                    </p>
                  </div>
                </div>

                <div className="mt-5 space-y-3">
                  <div className="space-y-1">
                    <div className="flex justify-between text-xs text-slate-400">
                      <span>
                        {t('track.completed_meta', { completed: stats.completed, total: stats.total })}
                      </span>
                      <span className="font-semibold text-slate-200">{stats.percent}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-academy-bg">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${accent.bar}`}
                        style={{ width: `${stats.percent}%` }}
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between pt-1">
                    <Link
                      to={`/catalog?track=${track.id}`}
                      className="text-xs font-medium text-slate-300 hover:text-white"
                    >
                      {t('track.syllabus')}
                    </Link>
                    {firstLesson && (
                      <Link
                        to={`/lesson/${firstLesson.slug}`}
                        className={`inline-flex items-center gap-1 text-xs font-semibold ${accent.text} hover:underline`}
                      >
                        {stats.completed > 0 ? t('track.continue') : t('track.start')}
                        <ArrowRight className="h-3.5 w-3.5" />
                      </Link>
                    )}
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      </section>

      <CommunityFeedbackSection />
    </div>
  )
}
