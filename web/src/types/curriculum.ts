export type Difficulty = 'Beginner' | 'Intermediate' | 'Advanced'

export interface LessonHeading {
  id: string
  title: string
}

export interface Course {
  id: string
  order: number
  title: string
  titleId?: string
  subtitle: string
  subtitleId?: string
  level: string
  levelId?: string
  attribution: string
  repoUrl: string
  trackIds: string[]
  trackCount: number
  lessonCount: number
  totalMinutes: number
}

export interface Track {
  id: string
  courseId: string
  order: number
  title: string
  titleId?: string
  subtitle: string
  subtitleId?: string
  icon: string
  accentColor: string
  lessonCount: number
  totalMinutes: number
  lessonSlugs: string[]
}

export interface LessonSummary {
  slug: string
  title: string
  titleId?: string
  courseId: string
  trackId: string
  order: number
  sourcePath: string
  sourceUrl: string
  excerpt: string
  excerptId?: string
  difficulty: Difficulty
  wordCount: number
  readingMinutes: number
  headings: LessonHeading[]
  headingsId?: LessonHeading[]
  hasIdTranslation: boolean
  prevSlug: string | null
  nextSlug: string | null
}

export interface LessonContent {
  slug: string
  title: string
  courseId: string
  trackId: string
  sourcePath: string
  sourceUrl: string
  difficulty: Difficulty
  wordCount: number
  readingMinutes: number
  headings: LessonHeading[]
  markdown: string
}

export interface Curriculum {
  generatedAt: string
  stats: {
    totalCourses: number
    totalTracks: number
    totalLessons: number
    translatedLessonsId: number
    totalMinutes: number
    totalAssets: number
  }
  courses: Course[]
  tracks: Track[]
  lessons: LessonSummary[]
}
