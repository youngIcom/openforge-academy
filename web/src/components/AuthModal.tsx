import { useState, type FormEvent } from 'react'
import { AlertCircle, CheckCircle2, Cloud, Github, Mail, X } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { useLocale } from '../context/LocaleContext'

interface AuthModalProps {
  open: boolean
  onClose: () => void
}

export function AuthModal({ open, onClose }: AuthModalProps) {
  const { isSupabaseConfigured, signInWithGitHub, signInWithEmail, signUpWithEmail } =
    useAuth()
  const { t } = useLocale()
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
        className="w-full max-w-md max-h-[90dvh] overflow-y-auto rounded-2xl border border-academy-border bg-academy-surface p-5 sm:p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-academy-mint/15 text-academy-mint border border-academy-mint/30">
              <Cloud className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">{t('auth.title')}</h2>
              <p className="text-xs text-slate-400">
                {t('auth.subtitle')}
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
              <p className="font-semibold">{t('auth.local_mode')}</p>
              <p className="mt-1 text-xs text-amber-200/80 leading-relaxed">
                {t('auth.local_desc')}
              </p>
            </div>

            <div className="rounded-xl border border-academy-border bg-academy-bg p-4 text-xs text-slate-300 space-y-2">
              <p className="font-semibold text-white">{t('auth.steps_title')}</p>
              <ol className="list-decimal pl-4 space-y-1.5 text-slate-300">
                <li>{t('auth.step_1')}</li>
                <li>
                  {t('auth.step_2').split('web/supabase/schema.sql')[0]}
                  <code className="font-mono text-sky-300">web/supabase/schema.sql</code>
                  {t('auth.step_2').split('web/supabase/schema.sql')[1]}
                </li>
                <li>{t('auth.step_3')}</li>
                <li>
                  {t('auth.step_4').split('web/.env.example')[0]}
                  <code className="font-mono text-sky-300">web/.env.example</code>
                  {t('auth.step_4').split('web/.env.example')[1].split('web/.env')[0]}
                  <code className="font-mono text-sky-300">web/.env</code>
                  {t('auth.step_4').split('web/.env')[1]?.split('VITE_SUPABASE_URL')[0]}
                  <code className="font-mono">VITE_SUPABASE_URL</code>
                  {' + '}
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
              {t('auth.github_button')}
            </button>

            <div className="relative flex items-center py-1">
              <div className="flex-grow border-t border-academy-border" />
              <span className="mx-3 text-[11px] uppercase tracking-wider text-slate-500">
                {t('auth.or_email')}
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
                {t('auth.tab_signin')}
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
                {t('auth.tab_signup')}
              </button>
            </div>

            <form onSubmit={handleEmailSubmit} className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">{t('auth.email_label')}</label>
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
                <label className="block text-xs font-medium text-slate-300 mb-1">{t('auth.password_label')}</label>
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
                {mode === 'signin' ? t('auth.btn_signin') : t('auth.btn_signup')}
              </button>
            </form>
          </div>
        )}
      </div>
    </div>
  )
}
