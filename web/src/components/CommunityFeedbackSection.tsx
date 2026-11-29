import { useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  ArrowBigUp,
  CheckCircle2,
  Lightbulb,
  Loader2,
  MessageSquareHeart,
  Send,
  Star,
} from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { useLocale } from '../context/LocaleContext'
import { supabase } from '../lib/supabase'
import { DIFFICULTY_STYLES } from '../lib/trackTheme'
import type { Difficulty } from '../types/curriculum'

interface SiteReview {
  id: string
  author_name: string
  rating: number
  comment: string
  created_at: string
}

interface TopicRequest {
  id: string
  author_name: string
  title: string
  category: string
  level: Difficulty
  details: string
  upvotes: number
  created_at: string
}

const REVIEWS_STORAGE_KEY = 'openforge_reviews_v1'
const REQUESTS_STORAGE_KEY = 'openforge_topic_requests_v1'
const UPVOTED_STORAGE_KEY = 'openforge_upvoted_v1'

const CATEGORY_OPTIONS = [
  { value: 'Programming', labelKey: 'feedback.cat_programming' },
  { value: 'Machine Learning', labelKey: 'feedback.cat_ml' },
  { value: 'AI Engineering', labelKey: 'feedback.cat_ai' },
  { value: 'Systems / DevOps', labelKey: 'feedback.cat_systems' },
  { value: 'Web Development', labelKey: 'feedback.cat_web' },
  { value: 'Other', labelKey: 'feedback.cat_other' },
] as const

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

function saveJson(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Ignore storage quota errors
  }
}

function formatShortDate(iso: string, locale: 'en' | 'id'): string {
  try {
    return new Intl.DateTimeFormat(locale === 'id' ? 'id-ID' : 'en-US', {
      month: 'short',
      day: 'numeric',
    }).format(new Date(iso))
  } catch {
    return ''
  }
}

export function CommunityFeedbackSection() {
  const { user } = useAuth()
  const { locale, t } = useLocale()

  const defaultAuthor =
    (user?.user_metadata?.user_name as string) ||
    (user?.user_metadata?.name as string) ||
    ''

  // Reviews state
  const [reviews, setReviews] = useState<SiteReview[]>(() =>
    loadJson<SiteReview[]>(REVIEWS_STORAGE_KEY, [])
  )
  const [rating, setRating] = useState<number>(5)
  const [hoverRating, setHoverRating] = useState<number>(0)
  const [reviewName, setReviewName] = useState(defaultAuthor)
  const [comment, setComment] = useState('')
  const [submittingReview, setSubmittingReview] = useState(false)
  const [reviewNotice, setReviewNotice] = useState<string | null>(null)

  // Topic Requests state
  const [requests, setRequests] = useState<TopicRequest[]>(() =>
    loadJson<TopicRequest[]>(REQUESTS_STORAGE_KEY, [])
  )
  const [upvotedIds, setUpvotedIds] = useState<string[]>(() =>
    loadJson<string[]>(UPVOTED_STORAGE_KEY, [])
  )
  const [topicTitle, setTopicTitle] = useState('')
  const [category, setCategory] = useState<string>('Programming')
  const [level, setLevel] = useState<Difficulty>('Beginner')
  const [details, setDetails] = useState('')
  const [requestName, setRequestName] = useState(defaultAuthor)
  const [submittingRequest, setSubmittingRequest] = useState(false)
  const [requestNotice, setRequestNotice] = useState<string | null>(null)

  useEffect(() => {
    if (defaultAuthor) {
      setReviewName((prev) => prev || defaultAuthor)
      setRequestName((prev) => prev || defaultAuthor)
    }
  }, [defaultAuthor])

  // Fetch reviews & requests from Supabase (gracefully ignore if tables aren't deployed yet)
  useEffect(() => {
    if (!supabase) return
    const client = supabase
    let cancelled = false

    async function loadCommunityData() {
      const [revRes, reqRes] = await Promise.all([
        client
          .from('site_reviews')
          .select('id, author_name, rating, comment, created_at')
          .order('created_at', { ascending: false })
          .limit(10),
        client
          .from('topic_requests')
          .select('id, author_name, title, category, level, details, upvotes, created_at')
          .order('upvotes', { ascending: false })
          .order('created_at', { ascending: false })
          .limit(15),
      ])

      if (cancelled) return

      if (!revRes.error && Array.isArray(revRes.data)) {
        const remote = revRes.data as SiteReview[]
        setReviews(remote)
        saveJson(REVIEWS_STORAGE_KEY, remote)
      }

      if (!reqRes.error && Array.isArray(reqRes.data)) {
        const remote = reqRes.data as TopicRequest[]
        setRequests(remote)
        saveJson(REQUESTS_STORAGE_KEY, remote)
      }
    }

    void loadCommunityData()
    return () => {
      cancelled = true
    }
  }, [])

  const averageRating = useMemo(() => {
    if (reviews.length === 0) return '0.0'
    const sum = reviews.reduce((acc, r) => acc + r.rating, 0)
    return (sum / reviews.length).toFixed(1)
  }, [reviews])

  const handleSubmitReview = async (e: FormEvent) => {
    e.preventDefault()
    setSubmittingReview(true)
    setReviewNotice(null)

    const cleanName = reviewName.trim().slice(0, 80) || (locale === 'id' ? 'Anonim' : 'Anonymous')
    const cleanComment = comment.trim().slice(0, 1000)

    const optimistic: SiteReview = {
      id: `local-${Date.now()}`,
      author_name: cleanName,
      rating,
      comment: cleanComment,
      created_at: new Date().toISOString(),
    }

    let savedToCloud = false
    if (supabase) {
      const { data, error } = await supabase
        .from('site_reviews')
        .insert({
          user_id: user?.id ?? null,
          author_name: cleanName,
          rating,
          comment: cleanComment,
        })
        .select('id, author_name, rating, comment, created_at')
        .single()

      if (!error && data) {
        savedToCloud = true
        const created = data as SiteReview
        setReviews((prev) => {
          const next = [created, ...prev].slice(0, 12)
          saveJson(REVIEWS_STORAGE_KEY, next)
          return next
        })
      }
    }

    if (!savedToCloud) {
      setReviews((prev) => {
        const next = [optimistic, ...prev].slice(0, 12)
        saveJson(REVIEWS_STORAGE_KEY, next)
        return next
      })
    }

    setComment('')
    setSubmittingReview(false)
    setReviewNotice(
      savedToCloud || !supabase
        ? t('feedback.review_thanks')
        : `${t('feedback.review_thanks')} (${t('feedback.local_saved_note')})`
    )
  }

  const handleSubmitRequest = async (e: FormEvent) => {
    e.preventDefault()
    const cleanTitle = topicTitle.trim().slice(0, 120)
    if (cleanTitle.length < 3) return

    setSubmittingRequest(true)
    setRequestNotice(null)

    const cleanName = requestName.trim().slice(0, 80) || (locale === 'id' ? 'Anonim' : 'Anonymous')
    const cleanDetails = details.trim().slice(0, 1000)

    const optimistic: TopicRequest = {
      id: `local-${Date.now()}`,
      author_name: cleanName,
      title: cleanTitle,
      category,
      level,
      details: cleanDetails,
      upvotes: 1,
      created_at: new Date().toISOString(),
    }

    let savedToCloud = false
    if (supabase) {
      const { data, error } = await supabase
        .from('topic_requests')
        .insert({
          user_id: user?.id ?? null,
          author_name: cleanName,
          title: cleanTitle,
          category,
          level,
          details: cleanDetails,
        })
        .select('id, author_name, title, category, level, details, upvotes, created_at')
        .single()

      if (!error && data) {
        savedToCloud = true
        const created = data as TopicRequest
        setRequests((prev) => {
          const next = [created, ...prev]
          saveJson(REQUESTS_STORAGE_KEY, next)
          return next
        })
        const nextUpvoted = Array.from(new Set([...upvotedIds, created.id]))
        setUpvotedIds(nextUpvoted)
        saveJson(UPVOTED_STORAGE_KEY, nextUpvoted)
      }
    }

    if (!savedToCloud) {
      setRequests((prev) => {
        const next = [optimistic, ...prev]
        saveJson(REQUESTS_STORAGE_KEY, next)
        return next
      })
      const nextUpvoted = Array.from(new Set([...upvotedIds, optimistic.id]))
      setUpvotedIds(nextUpvoted)
      saveJson(UPVOTED_STORAGE_KEY, nextUpvoted)
    }

    setTopicTitle('')
    setDetails('')
    setSubmittingRequest(false)
    setRequestNotice(
      savedToCloud || !supabase
        ? t('feedback.request_thanks')
        : `${t('feedback.request_thanks')} (${t('feedback.local_saved_note')})`
    )
  }

  const handleUpvote = async (req: TopicRequest) => {
    if (upvotedIds.includes(req.id)) return

    const nextUpvoted = [...upvotedIds, req.id]
    setUpvotedIds(nextUpvoted)
    saveJson(UPVOTED_STORAGE_KEY, nextUpvoted)

    setRequests((prev) => {
      const next = prev
        .map((item) =>
          item.id === req.id ? { ...item, upvotes: item.upvotes + 1 } : item
        )
        .sort((a, b) => b.upvotes - a.upvotes)
      saveJson(REQUESTS_STORAGE_KEY, next)
      return next
    })

    if (supabase && !req.id.startsWith('local-')) {
      const { data, error } = await supabase.rpc('increment_topic_upvote', {
        request_id: req.id,
      })
      if (!error && typeof data === 'number') {
        setRequests((prev) => {
          const next = prev
            .map((item) => (item.id === req.id ? { ...item, upvotes: data } : item))
            .sort((a, b) => b.upvotes - a.upvotes)
          saveJson(REQUESTS_STORAGE_KEY, next)
          return next
        })
      }
    }
  }

  const activeStar = hoverRating || rating

  return (
    <section id="community-feedback" className="scroll-mt-20 space-y-5 pt-4">
      <div className="space-y-1.5">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-semibold text-indigo-300">
          <MessageSquareHeart className="h-3.5 w-3.5" />
          {t('feedback.section_badge')}
        </span>
        <h2 className="text-xl sm:text-2xl font-bold text-white">
          {t('feedback.section_title')}
        </h2>
        <p className="max-w-2xl text-sm text-slate-400">{t('feedback.section_desc')}</p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Card 1: Website Rating & Reviews */}
        <div className="flex flex-col justify-between rounded-2xl border border-academy-border bg-academy-surface p-5 sm:p-6 space-y-5">
          <div className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-base sm:text-lg font-bold text-white">
                  {t('feedback.rate_title')}
                </h3>
                <p className="text-xs text-slate-400">{t('feedback.rate_subtitle')}</p>
              </div>
              {reviews.length > 0 && (
                <div className="flex items-center gap-1.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-xs font-bold text-amber-300">
                  <Star className="h-3.5 w-3.5 fill-amber-400 text-amber-400" />
                  <span>{t('feedback.avg_rating', { avg: averageRating })}</span>
                  <span className="font-normal text-amber-200/80">
                    (
                    {t('feedback.reviews_count', {
                      count: reviews.length,
                      plural: reviews.length === 1 ? '' : 's',
                    })}
                    )
                  </span>
                </div>
              )}
            </div>

            <form onSubmit={handleSubmitReview} className="space-y-3.5">
              {/* Interactive Star Picker */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-academy-border bg-academy-bg px-3.5 py-2.5">
                <div className="flex items-center gap-1" role="radiogroup" aria-label="Website rating">
                  {[1, 2, 3, 4, 5].map((starVal) => {
                    const filled = starVal <= activeStar
                    return (
                      <button
                        key={starVal}
                        type="button"
                        onMouseEnter={() => setHoverRating(starVal)}
                        onMouseLeave={() => setHoverRating(0)}
                        onClick={() => setRating(starVal)}
                        aria-label={`${starVal} / 5`}
                        className="rounded-lg p-1.5 transition-transform hover:scale-110 focus:outline-none"
                      >
                        <Star
                          className={`h-6 w-6 transition-colors ${
                            filled
                              ? 'fill-academy-accent text-academy-accent'
                              : 'text-slate-600 hover:text-slate-400'
                          }`}
                        />
                      </button>
                    )
                  })}
                </div>
                <span className="text-xs font-semibold text-academy-accent">
                  {t('feedback.select_rating', { rating: activeStar })}
                </span>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  {t('feedback.name_label')}
                </label>
                <input
                  type="text"
                  maxLength={80}
                  value={reviewName}
                  onChange={(e) => setReviewName(e.target.value)}
                  placeholder={t('feedback.name_placeholder')}
                  className="w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-academy-accent focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  {t('feedback.comment_label')}
                </label>
                <textarea
                  rows={3}
                  maxLength={1000}
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder={t('feedback.comment_placeholder')}
                  className="w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-academy-accent focus:outline-none"
                />
              </div>

              {reviewNotice && (
                <div className="flex items-start gap-2 rounded-xl border border-academy-mint/30 bg-academy-mint/10 p-3 text-xs text-emerald-200">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-academy-mint" />
                  <span>{reviewNotice}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={submittingReview}
                className="inline-flex w-full sm:w-auto items-center justify-center gap-2 rounded-xl bg-academy-accent px-4 py-2.5 text-xs font-bold text-slate-950 hover:bg-yellow-300 disabled:opacity-50 transition-colors"
              >
                {submittingReview ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                {t('feedback.submit_review')}
              </button>
            </form>
          </div>

          {/* Recent Reviews List */}
          <div className="border-t border-academy-border pt-4 space-y-2.5">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-400">
              {t('feedback.recent_reviews')}
            </p>
            {reviews.length === 0 ? (
              <p className="text-xs text-slate-500">{t('feedback.no_reviews')}</p>
            ) : (
              <div className="max-h-48 space-y-2 overflow-y-auto pr-1">
                {reviews.slice(0, 6).map((rev) => (
                  <div
                    key={rev.id}
                    className="rounded-xl border border-academy-border bg-academy-bg/70 p-3 space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-white truncate">{rev.author_name}</span>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <span className="inline-flex items-center gap-0.5 text-academy-accent font-semibold">
                          {rev.rating}
                          <Star className="h-3 w-3 fill-academy-accent" />
                        </span>
                        <span className="text-[11px] text-slate-500">
                          {formatShortDate(rev.created_at, locale)}
                        </span>
                      </div>
                    </div>
                    {rev.comment && (
                      <p className="text-xs text-slate-300 leading-relaxed break-words">
                        {rev.comment}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Card 2: Topic Request & Community Wishlist */}
        <div className="flex flex-col justify-between rounded-2xl border border-academy-border bg-academy-surface p-5 sm:p-6 space-y-5">
          <div className="space-y-4">
            <div className="flex items-start gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/10 text-sky-400">
                <Lightbulb className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-base sm:text-lg font-bold text-white">
                  {t('feedback.request_title')}
                </h3>
                <p className="text-xs text-slate-400">{t('feedback.request_subtitle')}</p>
              </div>
            </div>

            <form onSubmit={handleSubmitRequest} className="space-y-3.5">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  {t('feedback.topic_label')}
                </label>
                <input
                  type="text"
                  required
                  minLength={3}
                  maxLength={120}
                  value={topicTitle}
                  onChange={(e) => setTopicTitle(e.target.value)}
                  placeholder={t('feedback.topic_placeholder')}
                  className="w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-sky-400 focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-300">
                    {t('feedback.category_label')}
                  </label>
                  <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    className="w-full min-w-0 rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-slate-200 focus:border-sky-400 focus:outline-none"
                  >
                    {CATEGORY_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {t(opt.labelKey)}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-300">
                    {t('feedback.level_label')}
                  </label>
                  <select
                    value={level}
                    onChange={(e) => setLevel(e.target.value as Difficulty)}
                    className="w-full min-w-0 rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-slate-200 focus:border-sky-400 focus:outline-none"
                  >
                    <option value="Beginner">{t('catalog.level_beginner')}</option>
                    <option value="Intermediate">{t('catalog.level_intermediate')}</option>
                    <option value="Advanced">{t('catalog.level_advanced')}</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  {t('feedback.details_label')}
                </label>
                <textarea
                  rows={2}
                  maxLength={1000}
                  value={details}
                  onChange={(e) => setDetails(e.target.value)}
                  placeholder={t('feedback.details_placeholder')}
                  className="w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-sky-400 focus:outline-none"
                />
              </div>

              {requestNotice && (
                <div className="flex items-start gap-2 rounded-xl border border-sky-500/30 bg-sky-500/10 p-3 text-xs text-sky-200">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
                  <span>{requestNotice}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={submittingRequest || topicTitle.trim().length < 3}
                className="inline-flex w-full sm:w-auto items-center justify-center gap-2 rounded-xl bg-sky-400 px-4 py-2.5 text-xs font-bold text-slate-950 hover:bg-sky-300 disabled:opacity-50 transition-colors"
              >
                {submittingRequest ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                {t('feedback.submit_request')}
              </button>
            </form>
          </div>

          {/* Community Wishlist */}
          <div className="border-t border-academy-border pt-4 space-y-2.5">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-400">
              {t('feedback.wishlist_title')}
            </p>
            {requests.length === 0 ? (
              <p className="text-xs text-slate-500">{t('feedback.no_requests')}</p>
            ) : (
              <div className="max-h-48 space-y-2 overflow-y-auto pr-1">
                {requests.slice(0, 8).map((item) => {
                  const hasUpvoted = upvotedIds.includes(item.id)
                  return (
                    <div
                      key={item.id}
                      className="flex items-start justify-between gap-3 rounded-xl border border-academy-border bg-academy-bg/70 p-3"
                    >
                      <div className="min-w-0 space-y-1">
                        <p className="text-xs font-bold text-white break-words">{item.title}</p>
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                          <span className="rounded bg-academy-card px-1.5 py-0.5 font-medium text-slate-300 border border-academy-border">
                            {item.category}
                          </span>
                          <span
                            className={`rounded border px-1.5 py-0.5 font-medium ${
                              DIFFICULTY_STYLES[item.level] ?? DIFFICULTY_STYLES.Beginner
                            }`}
                          >
                            {item.level}
                          </span>
                        </div>
                        {item.details && (
                          <p className="text-[11px] text-slate-400 line-clamp-2 break-words">
                            {item.details}
                          </p>
                        )}
                      </div>

                      <button
                        type="button"
                        disabled={hasUpvoted}
                        onClick={() => void handleUpvote(item)}
                        title={hasUpvoted ? t('feedback.upvoted') : 'Upvote'}
                        className={`flex shrink-0 flex-col items-center justify-center rounded-xl border px-2.5 py-1.5 text-xs font-bold transition-colors ${
                          hasUpvoted
                            ? 'border-sky-500/40 bg-sky-500/15 text-sky-300'
                            : 'border-academy-border bg-academy-surface text-slate-300 hover:border-sky-400 hover:text-white'
                        }`}
                      >
                        <ArrowBigUp
                          className={`h-4 w-4 ${hasUpvoted ? 'fill-sky-400 text-sky-400' : ''}`}
                        />
                        <span>{item.upvotes}</span>
                      </button>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  )
}
