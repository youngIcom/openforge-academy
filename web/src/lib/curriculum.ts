import curriculumData from '../generated/curriculum.json'
import type { Course, Curriculum, LessonContent, LessonSummary, Track } from '../types/curriculum'

export const curriculum = curriculumData as Curriculum

const courseById = new Map<string, Course>(
  curriculum.courses.map((course) => [course.id, course])
)

const trackById = new Map<string, Track>(
  curriculum.tracks.map((track) => [track.id, track])
)

const lessonBySlug = new Map<string, LessonSummary>(
  curriculum.lessons.map((lesson) => [lesson.slug, lesson])
)

export function getCourse(courseId: string): Course | undefined {
  return courseById.get(courseId)
}

export function getCourseTracks(courseId: string): Track[] {
  return curriculum.tracks.filter((track) => track.courseId === courseId)
}

export function getTrack(trackId: string): Track | undefined {
  return trackById.get(trackId)
}

export function getLessonSummary(slug: string): LessonSummary | undefined {
  return lessonBySlug.get(slug)
}

export function getTrackLessons(trackId: string): LessonSummary[] {
  return curriculum.lessons.filter((lesson) => lesson.trackId === trackId)
}

export function localizeCourse(course: Course, locale: 'en' | 'id') {
  if (locale === 'id') {
    return {
      ...course,
      title: course.titleId || course.title,
      subtitle: course.subtitleId || course.subtitle,
      level: course.levelId || course.level,
    }
  }
  return course
}

export function localizeTrack(track: Track, locale: 'en' | 'id') {
  if (locale === 'id') {
    return {
      ...track,
      title: track.titleId || track.title,
      subtitle: track.subtitleId || track.subtitle,
    }
  }
  return track
}

export function localizeLesson(lesson: LessonSummary, locale: 'en' | 'id') {
  if (locale === 'id' && lesson.hasIdTranslation) {
    return {
      ...lesson,
      title: lesson.titleId || lesson.title,
      excerpt: lesson.excerptId || lesson.excerpt,
      headings: lesson.headingsId || lesson.headings,
    }
  }
  return lesson
}

export async function fetchLessonContent(
  slug: string,
  locale: 'en' | 'id' = 'en'
): Promise<LessonContent> {
  const base = import.meta.env.BASE_URL || '/'
  const normalizedBase = base.endsWith('/') ? base : `${base}/`
  const summary = getLessonSummary(slug)

  if (locale === 'id' && summary?.hasIdTranslation) {
    const idRes = await fetch(`${normalizedBase}content-lessons/${slug}.id.json`)
    if (idRes.ok) {
      return (await idRes.json()) as LessonContent
    }
  }

  const res = await fetch(`${normalizedBase}content-lessons/${slug}.json`)
  if (!res.ok) {
    throw new Error(`Failed to load lesson "${slug}" (${res.status})`)
  }
  return (await res.json()) as LessonContent
}
