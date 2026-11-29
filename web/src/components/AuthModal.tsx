import { useState, type FormEvent } from 'react'
import { AlertCircle, CheckCircle2, Cloud, Github, Mail, X } from 'lucide-react'
import { useAuth } from '../context/AuthContext'

interface AuthModalProps {
  open: boolean
  onClose: () => void
}

export function AuthModal({ open, onClose }: AuthModalProps) {
  const { isSupabaseConfigured, signInWithGitHub, signInWithEmail, signUpWithEmail } =
    useAuth()
  const [mode, setMode] = useState<'signin' | 'signup'>('signin')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [info, setInfo] = useState<string | null>(null)

  if (!open) return null

  const handleGitHub = async () => {
    setError(null)
    setSubmitting(true)
    const res = await signInWithGitHub()
    setSubmitting(false)
    if (res.error) setError(res.error)
  }

  const handleEmailSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    setInfo(null)
    setSubmitting(true)
    const res =
      mode === 'signin'
        ? await signInWithEmail(email, password)
        : await signUpWithEmail(email, password)
    setSubmitting(false)

    if (res.error) {
      setError(res.error)
      return
    }
    if (res.message) {
      setInfo(res.message)
      return
    }
    onClose()
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-2xl border border-academy-border bg-academy-surface p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-academy-mint/15 text-academy-mint border border-academy-mint/30">
              <Cloud className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">Cloud Progress Sync</h2>
              <p className="text-xs text-slate-400">
                Free GitHub & Email sync powered by Supabase
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-academy-card hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {!isSupabaseConfigured ? (
          <div className="mt-5 space-y-4">
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
              <p className="font-semibold">Running in Local Mode</p>
              <p className="mt-1 text-xs text-amber-200/80 leading-relaxed">
                Your progress, checkpoints, bookmarks, and streak are saved automatically in this
                browser&apos;s <code className="font-mono">localStorage</code>.
              </p>
            </div>

            <div className="rounded-xl border border-academy-border bg-academy-bg p-4 text-xs text-slate-300 space-y-2">
              <p className="font-semibold text-white">To enable free Supabase Cloud Sync:</p>
              <ol className="list-decimal pl-4 space-y-1.5 text-slate-300">
                <li>
                  Create a free project at <span className="text-academy-accent">supabase.com</span>.
                </li>
                <li>
                  Run <code className="font-mono text-sky-300">web/supabase/schema.sql</code> in the
                  Supabase SQL Editor.
                </li>
                <li>
                  Enable GitHub OAuth under Authentication → Providers (optional).
                </li>
                <li>
                  Copy <code className="font-mono text-sky-300">web/.env.example</code> to{' '}
                  <code className="font-mono text-sky-300">web/.env</code> and add{' '}
                  <code className="font-mono">VITE_SUPABASE_URL</code> +{' '}
                  <code className="font-mono">VITE_SUPABASE_ANON_KEY</code>.
                </li>
              </ol>
            </div>
          </div>
        ) : (
          <div className="mt-5 space-y-4">
            <button
              type="button"
              disabled={submitting}
              onClick={() => void handleGitHub()}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-600 bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50 transition-colors"
            >
              <Github className="h-4 w-4" />
              Continue with GitHub
            </button>

            <div className="relative flex items-center py-1">
              <div className="flex-grow border-t border-academy-border" />
              <span className="mx-3 text-[11px] uppercase tracking-wider text-slate-500">
                or email
              </span>
              <div className="flex-grow border-t border-academy-border" />
            </div>

            <div className="grid grid-cols-2 gap-1 rounded-xl bg-academy-bg p-1 border border-academy-border">
              <button
                type="button"
                onClick={() => {
                  setMode('signin')
                  setError(null)
                  setInfo(null)
                }}
                className={`rounded-lg py-1.5 text-xs font-semibold transition-colors ${
                  mode === 'signin'
                    ? 'bg-academy-card text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode('signup')
                  setError(null)
                  setInfo(null)
                }}
                className={`rounded-lg py-1.5 text-xs font-semibold transition-colors ${
                  mode === 'signup'
                    ? 'bg-academy-card text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Create Account
              </button>
            </div>

            <form onSubmit={handleEmailSubmit} className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Email</label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="student@university.edu"
                  className="w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-academy-accent focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Password</label>
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded-xl border border-academy-border bg-academy-bg px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-academy-accent focus:outline-none"
                />
              </div>

              {error && (
                <div className="flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{error}</span>
                </div>
              )}

              {info && (
                <div className="flex items-start gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
                  <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{info}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={submitting}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-academy-accent px-4 py-2.5 text-sm font-bold text-slate-950 hover:bg-yellow-300 disabled:opacity-50 transition-colors"
              >
                <Mail className="h-4 w-4" />
                {mode === 'signin' ? 'Sign In with Email' : 'Create Free Account'}
              </button>
            </form>
          </div>
        )}
      </div>
    </div>
  )
}
