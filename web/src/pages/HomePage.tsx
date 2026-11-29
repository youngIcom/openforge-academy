import {
  ArrowRight,
  Award,
  Bookmark,
  CheckCircle2,
  Clock,
  Cloud,
  Flame,
  FlaskConical,
  HardDrive,
  Play,
  Sparkles,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'
import { useProgress } from '../context/ProgressContext'
import { CURATED_LABS } from '../data/interactiveLabs'
import { curriculum, getLessonSummary, getTrackLessons } from '../lib/curriculum'
import { TRACK_ACCENTS, TRACK_ICONS } from '../lib/trackTheme'

interface HomePageProps {
  onOpenAuth: () => void
}

export function HomePage({ onOpenAuth }: HomePageProps) {
  const { user } = useAuth()
  const {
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
  const totalGradedLabs = Object.keys(CURATED_LABS).length

  const resumeLesson =
    (lastVisitedSlug ? getLessonSummary(lastVisitedSlug) : undefined) ??
    curriculum.lessons[0]

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-8 sm:px-6 space-y-10">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl border border-academy-border bg-gradient-to-br from-academy-surface via-academy-card to-[#131b2e] p-6 sm:p-10">
        <div className="grid gap-8 lg:grid-cols-[1.4fr_1fr] lg:items-center">
          <div className="space-y-5">
            <div className="inline-flex items-center gap-2 rounded-full border border-academy-accent/30 bg-academy-accent/10 px-3 py-1 text-xs font-semibold text-academy-accent">
              <Sparkles className="h-3.5 w-3.5" />
              <span>OpenForge Academy — Free &amp; Open-Source Interactive Learning</span>
            </div>

            <h1 className="text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
              Build Real Engineering Skills, Free &amp; Open-Source
            </h1>

            <p className="max-w-2xl text-sm sm:text-base text-slate-300 leading-relaxed">
              Interactive coding labs, quizzes, and structured tracks for Programming, Machine
              Learning, and AI Engineering — starting with our flagship Machine Learning Engineering
              track ({curriculum.stats.totalTracks} modules, {curriculum.stats.totalLessons}{' '}
              lessons).
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                to={`/lesson/${resumeLesson.slug}`}
                className="inline-flex items-center gap-2 rounded-xl bg-academy-accent px-5 py-3 text-sm font-bold text-slate-950 hover:bg-yellow-300 transition-colors"
              >
                <Play className="h-4 w-4 fill-slate-950" />
                {lastVisitedSlug ? 'Resume Learning' : 'Start First Lesson'}
              </Link>
              <Link
                to="/catalog"
                className="inline-flex items-center gap-2 rounded-xl border border-academy-border bg-academy-surface px-5 py-3 text-sm font-semibold text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
              >
                Browse Full Catalog
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>

          {/* Resume Card */}
          <div className="rounded-2xl border border-academy-border bg-academy-bg/80 p-5 space-y-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="font-semibold uppercase tracking-wider text-academy-mint">
                {lastVisitedSlug ? 'Up Next For You' : 'Recommended Start'}
              </span>
              <span className="inline-flex items-center gap-1">
                <Clock className="h-3.5 w-3.5" />
                {resumeLesson.readingMinutes} min read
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
                <span className="text-slate-400">Overall Course Progress</span>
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
            <span>Lessons Done</span>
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
            <span>Labs Passed</span>
            <FlaskConical className="h-4 w-4 text-academy-accent" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">
            {labsCompletedCount}{' '}
            <span className="text-sm font-medium text-slate-400">/ {totalGradedLabs}</span>
          </p>
        </div>

        <div className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Quizzes Passed</span>
            <Award className="h-4 w-4 text-indigo-400" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">{quizzesPassedCount}</p>
        </div>

        <div className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Study Streak</span>
            <Flame className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-2 text-2xl font-extrabold text-white">
            {streak.currentStreak}{' '}
            <span className="text-sm font-medium text-slate-400">
              day{streak.currentStreak === 1 ? '' : 's'}
            </span>
          </p>
        </div>

        <Link
          to="/bookmarks"
          className="rounded-2xl border border-academy-border bg-academy-surface p-4 sm:p-5 hover:border-slate-500 transition-colors"
        >
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Bookmarks</span>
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
            <span>Progress Storage</span>
            {user ? (
              <Cloud className="h-4 w-4 text-academy-mint" />
            ) : (
              <HardDrive className="h-4 w-4 text-amber-300" />
            )}
          </div>
          <p className="mt-2 text-base font-bold text-white">
            {user
              ? syncState === 'synced'
                ? 'Supabase Synced'
                : syncState === 'syncing'
                  ? 'Syncing...'
                  : 'Local Fallback'
              : 'Local Mode'}
          </p>
          <p className="mt-0.5 text-xs text-slate-400">
            {user ? 'Synced across your devices' : 'Click to enable GitHub cloud sync'}
          </p>
        </button>
      </section>

      {/* 7 Tracks Grid */}
      <section className="space-y-4">
        <div className="flex items-end justify-between">
          <div>
            <h2 className="text-xl font-bold text-white">
              Featured Path: Machine Learning &amp; AI Engineering
            </h2>
            <p className="text-sm text-slate-400">
              Master the full ML &amp; AI systems stack — with more Programming &amp; Systems paths
              coming soon.
            </p>
          </div>
          <Link
            to="/catalog"
            className="text-xs font-semibold text-academy-accent hover:underline"
          >
            View all {curriculum.stats.totalLessons} lessons →
          </Link>
        </div>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {curriculum.tracks.map((track) => {
            const Icon = TRACK_ICONS[track.icon] ?? TRACK_ICONS.BookOpen
            const accent = TRACK_ACCENTS[track.accentColor] ?? TRACK_ACCENTS.sky
            const stats = getTrackStats(track.id)
            const firstLesson = getTrackLessons(track.id)[0]

            return (
              <div
                key={track.id}
                className={`flex flex-col justify-between rounded-2xl border border-academy-border bg-academy-surface p-5 transition-colors ${accent.border}`}
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold ${accent.badge}`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      Track {track.order}
                    </span>
                    <span className="text-xs text-slate-400">
                      {track.lessonCount} lesson{track.lessonCount === 1 ? '' : 's'} •{' '}
                      {track.totalMinutes}m
                    </span>
                  </div>

                  <div>
                    <h3 className="text-lg font-bold text-white">{track.title}</h3>
                    <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                      {track.subtitle}
                    </p>
                  </div>
                </div>

                <div className="mt-5 space-y-3">
                  <div className="space-y-1">
                    <div className="flex justify-between text-xs text-slate-400">
                      <span>
                        {stats.completed} / {stats.total} completed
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
                      Syllabus
                    </Link>
                    {firstLesson && (
                      <Link
                        to={`/lesson/${firstLesson.slug}`}
                        className={`inline-flex items-center gap-1 text-xs font-semibold ${accent.text} hover:underline`}
                      >
                        {stats.completed > 0 ? 'Continue Track' : 'Start Track'}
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
    </div>
  )
}
