import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import { curriculum } from '../lib/curriculum'
import { supabase } from '../lib/supabase'
import type {
  LessonProgressRecord,
  LessonStatus,
  LocalProgressState,
  StreakStats,
  SyncState,
} from '../types/progress'
import { useAuth } from './AuthContext'

const STORAGE_KEY = 'mle_academy_progress_v1'

const DEFAULT_STATE: LocalProgressState = {
  lessons: {},
  lastVisitedSlug: null,
  streak: {
    currentStreak: 0,
    longestStreak: 0,
    lastActiveDate: null,
  },
}

const STATUS_RANK: Record<LessonStatus, number> = {
  not_started: 0,
  in_progress: 1,
  completed: 2,
}

function getLocalDateKey(date = new Date()): string {
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

function getYesterdayKey(): string {
  const d = new Date()
  d.setDate(d.getDate() - 1)
  return getLocalDateKey(d)
}

function bumpStreak(streak: StreakStats): { next: StreakStats; changed: boolean } {
  const today = getLocalDateKey()
  if (streak.lastActiveDate === today) {
    return { next: streak, changed: false }
  }
  const yesterday = getYesterdayKey()
  const nextCurrent = streak.lastActiveDate === yesterday ? streak.currentStreak + 1 : 1
  const nextLongest = Math.max(streak.longestStreak, nextCurrent)
  return {
    next: {
      currentStreak: nextCurrent,
      longestStreak: nextLongest,
      lastActiveDate: today,
    },
    changed: true,
  }
}

function loadLocalState(): LocalProgressState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return DEFAULT_STATE
    const parsed = JSON.parse(raw) as Partial<LocalProgressState>
    const normalizedLessons: Record<string, LessonProgressRecord> = {}
    for (const [slug, rec] of Object.entries(parsed.lessons ?? {})) {
      normalizedLessons[slug] = {
        lessonSlug: slug,
        status: rec.status ?? 'not_started',
        completedSections: rec.completedSections ?? [],
        bookmarked: Boolean(rec.bookmarked),
        labCompleted: Boolean(rec.labCompleted),
        quizScore: typeof rec.quizScore === 'number' ? rec.quizScore : null,
        updatedAt: rec.updatedAt ?? new Date().toISOString(),
      }
    }
    return {
      lessons: normalizedLessons,
      lastVisitedSlug: parsed.lastVisitedSlug ?? null,
      streak: {
        currentStreak: parsed.streak?.currentStreak ?? 0,
        longestStreak: parsed.streak?.longestStreak ?? 0,
        lastActiveDate: parsed.streak?.lastActiveDate ?? null,
      },
    }
  } catch {
    return DEFAULT_STATE
  }
}

function saveLocalState(state: LocalProgressState): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // Ignore storage quota errors
  }
}

function makeEmptyRecord(lessonSlug: string): LessonProgressRecord {
  return {
    lessonSlug,
    status: 'not_started',
    completedSections: [],
    bookmarked: false,
    labCompleted: false,
    quizScore: null,
    updatedAt: new Date().toISOString(),
  }
}

interface RemoteLessonRow {
  user_id: string
  lesson_slug: string
  status: LessonStatus
  completed_sections: string[] | null
  bookmarked: boolean
  lab_completed?: boolean | null
  quiz_score?: number | null
  updated_at: string
}

interface RemoteProfileRow {
  id: string
  current_streak: number
  longest_streak: number
  last_active_date: string | null
}

function mergeLessonRecords(
  local: LessonProgressRecord | undefined,
  remote: RemoteLessonRow | undefined,
  slug: string
): LessonProgressRecord {
  const mergedSections = Array.from(
    new Set([
      ...(local?.completedSections ?? []),
      ...(remote?.completed_sections ?? []),
    ])
  )
  const localRank = local ? STATUS_RANK[local.status] : 0
  const remoteRank = remote ? STATUS_RANK[remote.status] : 0
  let status: LessonStatus =
    localRank >= remoteRank
      ? local?.status ?? 'not_started'
      : remote?.status ?? 'not_started'

  if (status === 'not_started' && mergedSections.length > 0) {
    status = 'in_progress'
  }

  const localScore = local?.quizScore ?? null
  const remoteScore = typeof remote?.quiz_score === 'number' ? remote.quiz_score : null
  const quizScore =
    localScore !== null && remoteScore !== null
      ? Math.max(localScore, remoteScore)
      : (localScore ?? remoteScore)

  const localTime = local?.updatedAt ? Date.parse(local.updatedAt) : 0
  const remoteTime = remote?.updated_at ? Date.parse(remote.updated_at) : 0

  return {
    lessonSlug: slug,
    status,
    completedSections: mergedSections,
    bookmarked: Boolean(local?.bookmarked || remote?.bookmarked),
    labCompleted: Boolean(local?.labCompleted || remote?.lab_completed),
    quizScore,
    updatedAt: new Date(Math.max(localTime, remoteTime, Date.now())).toISOString(),
  }
}

interface ProgressContextValue {
  lessons: Record<string, LessonProgressRecord>
  lastVisitedSlug: string | null
  streak: StreakStats
  syncState: SyncState
  completedCount: number
  inProgressCount: number
  bookmarkCount: number
  labsCompletedCount: number
  quizzesPassedCount: number
  completionPercent: number
  getLessonProgress: (slug: string) => LessonProgressRecord
  getTrackStats: (trackId: string) => {
    total: number
    completed: number
    inProgress: number
    percent: number
  }
  recordVisit: (slug: string) => void
  toggleSection: (slug: string, sectionId: string, totalSections: number) => void
  markLessonComplete: (slug: string, allSectionIds?: string[]) => void
  markLessonIncomplete: (slug: string) => void
  toggleBookmark: (slug: string) => void
  markLabComplete: (slug: string) => void
  saveQuizScore: (slug: string, scorePercent: number) => void
}

const ProgressContext = createContext<ProgressContextValue | undefined>(undefined)

export function ProgressProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth()
  const [state, setState] = useState<LocalProgressState>(() => loadLocalState())
  const [syncState, setSyncState] = useState<SyncState>('local')

  // Sync with Supabase when user signs in
  useEffect(() => {
    if (!user || !supabase) {
      setSyncState('local')
      return
    }

    let cancelled = false
    const client = supabase

    async function syncFromCloud() {
      setSyncState('syncing')
      try {
        const [progressRes, profileRes] = await Promise.all([
          client
            .from('lesson_progress')
            .select('user_id, lesson_slug, status, completed_sections, bookmarked, lab_completed, quiz_score, updated_at')
            .eq('user_id', user!.id),
          client
            .from('profiles')
            .select('id, current_streak, longest_streak, last_active_date')
            .eq('id', user!.id)
            .maybeSingle(),
        ])

        if (progressRes.error) throw progressRes.error
        if (cancelled) return

        const remoteRows = (progressRes.data ?? []) as RemoteLessonRow[]
        const remoteBySlug = new Map(remoteRows.map((r) => [r.lesson_slug, r]))
        const currentLocal = loadLocalState()

        const allSlugs = new Set([
          ...Object.keys(currentLocal.lessons),
          ...remoteRows.map((r) => r.lesson_slug),
        ])

        const mergedLessons: Record<string, LessonProgressRecord> = {}
        const upsertRows: Array<{
          user_id: string
          lesson_slug: string
          status: LessonStatus
          completed_sections: string[]
          bookmarked: boolean
          lab_completed: boolean
          quiz_score: number | null
          updated_at: string
        }> = []

        for (const slug of allSlugs) {
          const localRec = currentLocal.lessons[slug]
          const remoteRec = remoteBySlug.get(slug)
          const merged = mergeLessonRecords(localRec, remoteRec, slug)
          mergedLessons[slug] = merged

          const needsCloudWrite =
            !remoteRec ||
            remoteRec.status !== merged.status ||
            remoteRec.bookmarked !== merged.bookmarked ||
            Boolean(remoteRec.lab_completed) !== merged.labCompleted ||
            (remoteRec.quiz_score ?? null) !== merged.quizScore ||
            (remoteRec.completed_sections ?? []).length !== merged.completedSections.length

          if (needsCloudWrite) {
            upsertRows.push({
              user_id: user!.id,
              lesson_slug: slug,
              status: merged.status,
              completed_sections: merged.completedSections,
              bookmarked: merged.bookmarked,
              lab_completed: merged.labCompleted,
              quiz_score: merged.quizScore,
              updated_at: merged.updatedAt,
            })
          }
        }

        if (upsertRows.length > 0) {
          const { error: upsertErr } = await client
            .from('lesson_progress')
            .upsert(upsertRows, { onConflict: 'user_id,lesson_slug' })
          if (upsertErr) throw upsertErr
        }

        const remoteProfile = profileRes.data as RemoteProfileRow | null
        const mergedStreak: StreakStats = {
          currentStreak: Math.max(
            currentLocal.streak.currentStreak,
            remoteProfile?.current_streak ?? 0
          ),
          longestStreak: Math.max(
            currentLocal.streak.longestStreak,
            remoteProfile?.longest_streak ?? 0
          ),
          lastActiveDate:
            [currentLocal.streak.lastActiveDate, remoteProfile?.last_active_date]
              .filter(Boolean)
              .sort()
              .pop() ?? null,
        }

        if (
          !remoteProfile ||
          mergedStreak.currentStreak !== remoteProfile.current_streak ||
          mergedStreak.longestStreak !== remoteProfile.longest_streak ||
          mergedStreak.lastActiveDate !== remoteProfile.last_active_date
        ) {
          await client.from('profiles').upsert(
            {
              id: user!.id,
              current_streak: mergedStreak.currentStreak,
              longest_streak: mergedStreak.longestStreak,
              last_active_date: mergedStreak.lastActiveDate,
              updated_at: new Date().toISOString(),
            },
            { onConflict: 'id' }
          )
        }

        if (cancelled) return

        const nextState: LocalProgressState = {
          lessons: mergedLessons,
          lastVisitedSlug: currentLocal.lastVisitedSlug,
          streak: mergedStreak,
        }
        saveLocalState(nextState)
        setState(nextState)
        setSyncState('synced')
      } catch (err) {
        console.error('[progress] Supabase sync failed:', err)
        if (!cancelled) setSyncState('error')
      }
    }

    syncFromCloud()

    return () => {
      cancelled = true
    }
  }, [user])

  const pushRecordToCloud = useCallback(
    async (record: LessonProgressRecord, streakUpdate?: StreakStats) => {
      if (!user || !supabase) return
      setSyncState('syncing')
      try {
        const { error } = await supabase.from('lesson_progress').upsert(
          {
            user_id: user.id,
            lesson_slug: record.lessonSlug,
            status: record.status,
            completed_sections: record.completedSections,
            bookmarked: record.bookmarked,
            lab_completed: record.labCompleted,
            quiz_score: record.quizScore,
            updated_at: record.updatedAt,
          },
          { onConflict: 'user_id,lesson_slug' }
        )
        if (error) throw error

        if (streakUpdate) {
          const { error: profileErr } = await supabase.from('profiles').upsert(
            {
              id: user.id,
              current_streak: streakUpdate.currentStreak,
              longest_streak: streakUpdate.longestStreak,
              last_active_date: streakUpdate.lastActiveDate,
              updated_at: new Date().toISOString(),
            },
            { onConflict: 'id' }
          )
          if (profileErr) throw profileErr
        }

        setSyncState('synced')
      } catch (err) {
        console.error('[progress] Failed to sync update:', err)
        setSyncState('error')
      }
    },
    [user]
  )

  const mutateRecord = useCallback(
    (
      slug: string,
      updater: (prev: LessonProgressRecord) => LessonProgressRecord,
      options?: { bumpDailyStreak?: boolean }
    ) => {
      let updatedRecord!: LessonProgressRecord
      let streakToSync: StreakStats | undefined

      setState((prev) => {
        const current = prev.lessons[slug] ?? makeEmptyRecord(slug)
        updatedRecord = {
          ...updater(current),
          lessonSlug: slug,
          updatedAt: new Date().toISOString(),
        }

        let nextStreak = prev.streak
        if (options?.bumpDailyStreak) {
          const bumped = bumpStreak(prev.streak)
          nextStreak = bumped.next
          if (bumped.changed) {
            streakToSync = bumped.next
          }
        }

        const nextState: LocalProgressState = {
          ...prev,
          lessons: {
            ...prev.lessons,
            [slug]: updatedRecord,
          },
          streak: nextStreak,
        }
        saveLocalState(nextState)
        return nextState
      })

      void pushRecordToCloud(updatedRecord, streakToSync)
    },
    [pushRecordToCloud]
  )

  const recordVisit = useCallback(
    (slug: string) => {
      let createdOrChanged: LessonProgressRecord | null = null
      setState((prev) => {
        const existing = prev.lessons[slug]
        let nextLessons = prev.lessons
        if (!existing || existing.status === 'not_started') {
          const updated: LessonProgressRecord = {
            ...(existing ?? makeEmptyRecord(slug)),
            status: 'in_progress',
            updatedAt: new Date().toISOString(),
          }
          createdOrChanged = updated
          nextLessons = { ...prev.lessons, [slug]: updated }
        }
        if (prev.lastVisitedSlug === slug && !createdOrChanged) {
          return prev
        }
        const nextState: LocalProgressState = {
          ...prev,
          lastVisitedSlug: slug,
          lessons: nextLessons,
        }
        saveLocalState(nextState)
        return nextState
      })
      if (createdOrChanged) {
        void pushRecordToCloud(createdOrChanged)
      }
    },
    [pushRecordToCloud]
  )

  const toggleSection = useCallback(
    (slug: string, sectionId: string, totalSections: number) => {
      mutateRecord(
        slug,
        (prev) => {
          const exists = prev.completedSections.includes(sectionId)
          const nextSections = exists
            ? prev.completedSections.filter((s) => s !== sectionId)
            : [...prev.completedSections, sectionId]

          let nextStatus: LessonStatus = prev.status
          if (totalSections > 0 && nextSections.length >= totalSections) {
            nextStatus = 'completed'
          } else if (nextSections.length > 0 && prev.status === 'not_started') {
            nextStatus = 'in_progress'
          } else if (exists && prev.status === 'completed') {
            nextStatus = nextSections.length > 0 ? 'in_progress' : 'not_started'
          }

          return {
            ...prev,
            completedSections: nextSections,
            status: nextStatus,
          }
        },
        { bumpDailyStreak: true }
      )
    },
    [mutateRecord]
  )

  const markLessonComplete = useCallback(
    (slug: string, allSectionIds?: string[]) => {
      mutateRecord(
        slug,
        (prev) => ({
          ...prev,
          status: 'completed',
          completedSections: allSectionIds
            ? Array.from(new Set([...prev.completedSections, ...allSectionIds]))
            : prev.completedSections,
        }),
        { bumpDailyStreak: true }
      )
    },
    [mutateRecord]
  )

  const markLessonIncomplete = useCallback(
    (slug: string) => {
      mutateRecord(slug, (prev) => ({
        ...prev,
        status: prev.completedSections.length > 0 ? 'in_progress' : 'not_started',
      }))
    },
    [mutateRecord]
  )

  const toggleBookmark = useCallback(
    (slug: string) => {
      mutateRecord(slug, (prev) => ({
        ...prev,
        bookmarked: !prev.bookmarked,
      }))
    },
    [mutateRecord]
  )

  const markLabComplete = useCallback(
    (slug: string) => {
      mutateRecord(
        slug,
        (prev) => ({
          ...prev,
          labCompleted: true,
          status: prev.status === 'not_started' ? 'in_progress' : prev.status,
        }),
        { bumpDailyStreak: true }
      )
    },
    [mutateRecord]
  )

  const saveQuizScore = useCallback(
    (slug: string, scorePercent: number) => {
      mutateRecord(
        slug,
        (prev) => ({
          ...prev,
          quizScore:
            prev.quizScore !== null
              ? Math.max(prev.quizScore, scorePercent)
              : scorePercent,
          status: prev.status === 'not_started' ? 'in_progress' : prev.status,
        }),
        { bumpDailyStreak: true }
      )
    },
    [mutateRecord]
  )

  const getLessonProgress = useCallback(
    (slug: string): LessonProgressRecord => {
      return state.lessons[slug] ?? makeEmptyRecord(slug)
    },
    [state.lessons]
  )

  const getTrackStats = useCallback(
    (trackId: string) => {
      const track = curriculum.tracks.find((t) => t.id === trackId)
      if (!track) return { total: 0, completed: 0, inProgress: 0, percent: 0 }
      let completed = 0
      let inProgress = 0
      for (const slug of track.lessonSlugs) {
        const rec = state.lessons[slug]
        if (rec?.status === 'completed') completed += 1
        else if (rec?.status === 'in_progress') inProgress += 1
      }
      const total = track.lessonCount
      const percent = total > 0 ? Math.round((completed / total) * 100) : 0
      return { total, completed, inProgress, percent }
    },
    [state.lessons]
  )

  const summary = useMemo(() => {
    const records = Object.values(state.lessons)
    const completedCount = records.filter((r) => r.status === 'completed').length
    const inProgressCount = records.filter((r) => r.status === 'in_progress').length
    const bookmarkCount = records.filter((r) => r.bookmarked).length
    const labsCompletedCount = records.filter((r) => r.labCompleted).length
    const quizzesPassedCount = records.filter(
      (r) => typeof r.quizScore === 'number' && r.quizScore >= 70
    ).length
    const total = curriculum.stats.totalLessons
    const completionPercent = total > 0 ? Math.round((completedCount / total) * 100) : 0
    return {
      completedCount,
      inProgressCount,
      bookmarkCount,
      labsCompletedCount,
      quizzesPassedCount,
      completionPercent,
    }
  }, [state.lessons])

  return (
    <ProgressContext.Provider
      value={{
        lessons: state.lessons,
        lastVisitedSlug: state.lastVisitedSlug,
        streak: state.streak,
        syncState,
        completedCount: summary.completedCount,
        inProgressCount: summary.inProgressCount,
        bookmarkCount: summary.bookmarkCount,
        labsCompletedCount: summary.labsCompletedCount,
        quizzesPassedCount: summary.quizzesPassedCount,
        completionPercent: summary.completionPercent,
        getLessonProgress,
        getTrackStats,
        recordVisit,
        toggleSection,
        markLessonComplete,
        markLessonIncomplete,
        toggleBookmark,
        markLabComplete,
        saveQuizScore,
      }}
    >
      {children}
    </ProgressContext.Provider>
  )
}

export function useProgress(): ProgressContextValue {
  const ctx = useContext(ProgressContext)
  if (!ctx) {
    throw new Error('useProgress must be used inside a ProgressProvider')
  }
  return ctx
}
