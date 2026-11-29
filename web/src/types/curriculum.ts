export type Difficulty = 'Beginner' | 'Intermediate' | 'Advanced'

export interface LessonHeading {
  id: string
  title: string
}

export interface Track {
  id: string
  order: number
  title: string
  subtitle: string
  icon: string
  accentColor: string
  lessonCount: number
  totalMinutes: number
  lessonSlugs: string[]
}

export interface LessonSummary {
  slug: string
  title: string
  trackId: string
  order: number
  sourcePath: string
  excerpt: string
  difficulty: Difficulty
  wordCount: number
  readingMinutes: number
  headings: LessonHeading[]
  prevSlug: string | null
  nextSlug: string | null
}

export interface LessonContent {
  slug: string
  title: string
  trackId: string
  sourcePath: string
  difficulty: Difficulty
  wordCount: number
  readingMinutes: number
  headings: LessonHeading[]
  markdown: string
}

export interface Curriculum {
  generatedAt: string
  stats: {
    totalTracks: number
    totalLessons: number
    totalMinutes: number
    totalAssets: number
  }
  tracks: Track[]
  lessons: LessonSummary[]
}
