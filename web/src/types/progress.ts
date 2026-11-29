export type LessonStatus = 'not_started' | 'in_progress' | 'completed'

export interface LessonProgressRecord {
  lessonSlug: string
  status: LessonStatus
  completedSections: string[]
  bookmarked: boolean
  labCompleted: boolean
  quizScore: number | null
  updatedAt: string
}

export interface StreakStats {
  currentStreak: number
  longestStreak: number
  lastActiveDate: string | null
}

export interface LocalProgressState {
  lessons: Record<string, LessonProgressRecord>
  lastVisitedSlug: string | null
  streak: StreakStats
}

export type SyncState = 'local' | 'syncing' | 'synced' | 'error'
