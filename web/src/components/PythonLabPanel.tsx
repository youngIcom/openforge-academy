import { useEffect, useState } from 'react'
import Editor from '@monaco-editor/react'
import {
  CheckCircle2,
  Code2,
  ExternalLink,
  FlaskConical,
  Lightbulb,
  Loader2,
  Play,
  RotateCcw,
  Terminal,
  XCircle,
} from 'lucide-react'
import { useLocale } from '../context/LocaleContext'
import { useProgress } from '../context/ProgressContext'
import { getLessonLab, isCodespacesRecommended } from '../data/interactiveLabs'
import {
  runPythonInBrowser,
  type PyodideRuntimeStatus,
  type PythonRunResult,
} from '../lib/pyodideRunner'

interface PythonLabPanelProps {
  slug: string
  lessonTitle: string
  trackId: string
}

export function PythonLabPanel({ slug, lessonTitle, trackId }: PythonLabPanelProps) {
  const { locale, t } = useLocale()
  const lab = getLessonLab(slug, lessonTitle, locale)
  const { getLessonProgress, markLabComplete } = useProgress()
  const progress = getLessonProgress(slug)

  const storageKey = `mle_academy_code_${slug}`
  const [code, setCode] = useState<string>(() => {
    try {
      return localStorage.getItem(storageKey) ?? lab.starterCode
    } catch {
      return lab.starterCode
    }
  })
  const [status, setStatus] = useState<PyodideRuntimeStatus>('idle')
  const [result, setResult] = useState<PythonRunResult | null>(null)
  const [showHint, setShowHint] = useState(false)

  useEffect(() => {
    try {
      setCode(localStorage.getItem(storageKey) ?? lab.starterCode)
    } catch {
      setCode(lab.starterCode)
    }
    setResult(null)
    setShowHint(false)
  }, [slug, storageKey, lab.starterCode])

  const handleCodeChange = (val: string | undefined) => {
    const next = val ?? ''
    setCode(next)
    try {
      localStorage.setItem(storageKey, next)
    } catch {
      // Ignore quota errors
    }
  }

  const execute = async (withTests: boolean) => {
    const res = await runPythonInBrowser({
      code,
      testCode: withTests ? lab.testCode : '',
      onStatus: setStatus,
    })
    setResult(res)
    if (
      withTests &&
      !res.error &&
      res.testResults.length > 0 &&
      res.testResults.every((t) => t.passed)
    ) {
      markLabComplete(slug)
    }
  }

  const handleReset = () => {
    setCode(lab.starterCode)
    setResult(null)
    try {
      localStorage.removeItem(storageKey)
    } catch {
      // Ignore
    }
  }

  const handleLoadSolution = () => {
    if (!lab.solutionCode) return
    setCode(lab.solutionCode)
    try {
      localStorage.setItem(storageKey, lab.solutionCode)
    } catch {
      // Ignore
    }
  }

  const isBusy = status !== 'idle'
  const showCodespaces = isCodespacesRecommended(trackId)

  return (
    <div className="flex h-full flex-col gap-3">
      {/* Lab Header */}
      <div className="rounded-xl border border-academy-border bg-academy-bg/80 p-3.5 space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 shrink-0 text-academy-accent" />
            <h3 className="text-xs font-bold text-white">{lab.title}</h3>
          </div>
          {progress.labCompleted && (
            <span className="inline-flex items-center gap-1 rounded-full border border-academy-mint/40 bg-academy-mint/15 px-2 py-0.5 text-[10px] font-semibold text-academy-mint">
              <CheckCircle2 className="h-3 w-3" />
              {t('lab.passed')}
            </span>
          )}
        </div>
        <p className="text-xs text-slate-300 leading-relaxed">{lab.prompt}</p>

        <div className="flex flex-wrap items-center gap-2 pt-0.5">
          <button
            type="button"
            onClick={() => setShowHint((v) => !v)}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-300 hover:underline"
          >
            <Lightbulb className="h-3 w-3" />
            {showHint ? t('lab.hide_hint') : t('lab.show_hint')}
          </button>
          {!lab.isSandbox && lab.solutionCode && (
            <button
              type="button"
              onClick={handleLoadSolution}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-400 hover:text-white"
            >
              <Code2 className="h-3 w-3" />
              {t('lab.load_solution')}
            </button>
          )}
        </div>

        {showHint && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-[11px] text-amber-200 leading-relaxed">
            {lab.hint}
          </div>
        )}
      </div>

      {/* Monaco Editor */}
      <div className="flex flex-1 min-h-[260px] flex-col overflow-hidden rounded-xl border border-academy-border bg-[#1e1e1e]">
        <div className="flex items-center justify-between border-b border-academy-border bg-academy-surface px-3 py-1.5 text-[11px] text-slate-400">
          <span className="font-mono">main.py (Python WASM)</span>
          <span className="flex items-center gap-1.5">
            {status === 'loading' && (
              <>
                <Loader2 className="h-3 w-3 animate-spin text-sky-400" />
                <span className="text-sky-300">{t('lab.loading_runtime')}</span>
              </>
            )}
            {status === 'running' && (
              <>
                <Loader2 className="h-3 w-3 animate-spin text-academy-accent" />
                <span className="text-academy-accent">{t('lab.running')}</span>
              </>
            )}
            {status === 'idle' && <span className="text-slate-500">{t('lab.ready')}</span>}
          </span>
        </div>

        <div className="h-[300px] sm:h-[360px] lg:h-full lg:flex-1 lg:min-h-[240px]">
          <Editor
            height="100%"
            defaultLanguage="python"
            theme="vs-dark"
            value={code}
            onChange={handleCodeChange}
            options={{
              minimap: { enabled: false },
              fontSize: 13,
              lineNumbers: 'on',
              scrollBeyondLastLine: false,
              wordWrap: 'on',
              tabSize: 4,
              automaticLayout: true,
              padding: { top: 10, bottom: 10 },
            }}
          />
        </div>

        {/* Action Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-academy-border bg-academy-surface px-3 py-2">
          <button
            type="button"
            onClick={handleReset}
            disabled={isBusy}
            className="inline-flex min-h-[36px] items-center gap-1 rounded-lg border border-academy-border bg-academy-bg px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:text-white disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t('lab.reset')}
          </button>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void execute(false)}
              disabled={isBusy}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-academy-border bg-academy-card px-3 py-1.5 text-xs font-semibold text-white hover:border-slate-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {t('lab.run')}
            </button>
            {!lab.isSandbox && (
              <button
                type="button"
                onClick={() => void execute(true)}
                disabled={isBusy}
                className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg bg-academy-accent px-3.5 py-1.5 text-xs font-bold text-slate-950 hover:bg-yellow-300 disabled:opacity-50"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {t('lab.check_tests')}
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Console & Test Output */}
      {result && (
        <div className="max-h-56 overflow-y-auto rounded-xl border border-academy-border bg-[#0b0f17] p-3 space-y-2.5 text-xs">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Terminal className="h-3.5 w-3.5" />
            {t('lab.output')}
          </div>

          {result.stdout && (
            <pre className="whitespace-pre-wrap font-mono text-slate-200 leading-relaxed">
              {result.stdout}
            </pre>
          )}

          {(result.stderr || result.error) && (
            <pre className="whitespace-pre-wrap rounded-lg border border-rose-500/30 bg-rose-500/10 p-2 font-mono text-[11px] text-rose-200">
              {result.error || result.stderr}
            </pre>
          )}

          {!result.stdout && !result.stderr && !result.error && result.testResults.length === 0 && (
            <p className="text-slate-500 italic">{t('lab.no_output')}</p>
          )}

          {result.testResults.length > 0 && (
            <div className="space-y-1.5 pt-1 border-t border-academy-border/60">
              {result.testResults.map((tr, i) => (
                <div
                  key={`${tr.name}-${i}`}
                  className={`flex items-start gap-2 rounded-lg border px-2.5 py-1.5 ${
                    tr.passed
                      ? 'border-academy-mint/30 bg-academy-mint/10 text-emerald-200'
                      : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
                  }`}
                >
                  {tr.passed ? (
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-academy-mint" />
                  ) : (
                    <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                  )}
                  <div className="min-w-0">
                    <p className="font-semibold">{tr.name}</p>
                    {tr.error && (
                      <p className="mt-0.5 font-mono text-[11px] opacity-90">{tr.error}</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Codespaces CTA for Heavy GPU/SLURM Chapters */}
      {showCodespaces && (
        <a
          href="https://codespaces.new/stas00/ml-engineering?quickstart=1"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center justify-between gap-2 rounded-xl border border-academy-border bg-academy-bg/80 px-3 py-2 text-xs text-slate-300 hover:border-sky-400/50 hover:text-white transition-colors"
        >
          <span>{t('lab.codespaces')}</span>
          <ExternalLink className="h-3.5 w-3.5 shrink-0 text-sky-400" />
        </a>
      )}
    </div>
  )
}
