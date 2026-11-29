import { useEffect, useState } from 'react'
import { Award, CheckCircle2, HelpCircle, RotateCcw, XCircle } from 'lucide-react'
import { useProgress } from '../context/ProgressContext'
import { getLessonQuiz } from '../data/interactiveLabs'

interface QuizPanelProps {
  slug: string
  trackId: string
}

export function QuizPanel({ slug, trackId }: QuizPanelProps) {
  const questions = getLessonQuiz(slug, trackId)
  const { getLessonProgress, saveQuizScore } = useProgress()
  const progress = getLessonProgress(slug)

  const [selected, setSelected] = useState<Record<string, number>>({})
  const [submitted, setSubmitted] = useState(false)

  useEffect(() => {
    setSelected({})
    setSubmitted(false)
  }, [slug])

  const allAnswered = questions.every((q) => typeof selected[q.id] === 'number')
  const correctCount = questions.filter((q) => selected[q.id] === q.correctIndex).length
  const scorePercent =
    questions.length > 0 ? Math.round((correctCount / questions.length) * 100) : 0

  const handleSubmit = () => {
    if (!allAnswered) return
    setSubmitted(true)
    saveQuizScore(slug, scorePercent)
  }

  const handleReset = () => {
    setSelected({})
    setSubmitted(false)
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-xl border border-academy-border bg-academy-bg/80 p-3.5">
        <div className="flex items-center gap-2">
          <HelpCircle className="h-4 w-4 text-sky-400" />
          <div>
            <h3 className="text-xs font-bold text-white">Concept Check Quiz</h3>
            <p className="text-[11px] text-slate-400">
              {questions.length} question{questions.length === 1 ? '' : 's'} • Pass ≥ 70%
            </p>
          </div>
        </div>
        {progress.quizScore !== null && (
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
              progress.quizScore >= 70
                ? 'border-academy-mint/40 bg-academy-mint/15 text-academy-mint'
                : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
            }`}
          >
            <Award className="h-3 w-3" />
            Best: {progress.quizScore}%
          </span>
        )}
      </div>

      {submitted && (
        <div
          className={`rounded-xl border p-3.5 text-xs ${
            scorePercent >= 70
              ? 'border-academy-mint/40 bg-academy-mint/10 text-emerald-200'
              : 'border-amber-500/40 bg-amber-500/10 text-amber-200'
          }`}
        >
          <p className="font-bold">
            Score: {correctCount}/{questions.length} ({scorePercent}%)
            {scorePercent >= 70 ? ' — Great job!' : ' — Review explanations and retry.'}
          </p>
        </div>
      )}

      <div className="space-y-4">
        {questions.map((q, qIdx) => {
          const picked = selected[q.id]
          return (
            <div
              key={q.id}
              className="rounded-xl border border-academy-border bg-academy-bg/60 p-3.5 space-y-2.5"
            >
              <p className="text-xs font-semibold text-white leading-relaxed">
                {qIdx + 1}. {q.question}
              </p>
              <div className="space-y-1.5">
                {q.options.map((opt, optIdx) => {
                  const isPicked = picked === optIdx
                  const isCorrect = optIdx === q.correctIndex

                  let style =
                    'border-academy-border bg-academy-surface/70 text-slate-300 hover:border-slate-500'
                  if (!submitted && isPicked) {
                    style = 'border-academy-accent bg-academy-accent/15 text-white'
                  } else if (submitted && isCorrect) {
                    style = 'border-academy-mint/50 bg-academy-mint/15 text-emerald-200'
                  } else if (submitted && isPicked && !isCorrect) {
                    style = 'border-rose-500/50 bg-rose-500/15 text-rose-200'
                  }

                  return (
                    <button
                      key={optIdx}
                      type="button"
                      disabled={submitted}
                      onClick={() => setSelected((prev) => ({ ...prev, [q.id]: optIdx }))}
                      className={`flex w-full items-start gap-2 rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${style}`}
                    >
                      <span className="mt-0.5 shrink-0 font-mono text-[10px] opacity-70">
                        {String.fromCharCode(65 + optIdx)}.
                      </span>
                      <span className="flex-1 leading-snug">{opt}</span>
                      {submitted && isCorrect && (
                        <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-academy-mint" />
                      )}
                      {submitted && isPicked && !isCorrect && (
                        <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                      )}
                    </button>
                  )
                })}
              </div>

              {submitted && (
                <p className="rounded-lg bg-academy-surface px-2.5 py-2 text-[11px] text-slate-300 leading-relaxed">
                  <span className="font-semibold text-white">Explanation: </span>
                  {q.explanation}
                </p>
              )}
            </div>
          )
        })}
      </div>

      <div className="flex justify-end gap-2">
        {submitted ? (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-xl border border-academy-border bg-academy-card px-4 py-2 text-xs font-semibold text-white hover:border-slate-500"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Retake Quiz
          </button>
        ) : (
          <button
            type="button"
            disabled={!allAnswered}
            onClick={handleSubmit}
            className="inline-flex items-center gap-1.5 rounded-xl bg-academy-accent px-4 py-2 text-xs font-bold text-slate-950 hover:bg-yellow-300 disabled:opacity-40"
          >
            Submit Answers
          </button>
        )}
      </div>
    </div>
  )
}
