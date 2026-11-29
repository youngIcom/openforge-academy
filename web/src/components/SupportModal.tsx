import { Coffee, ExternalLink, Github, Heart, Linkedin, Star, X } from 'lucide-react'
import { isPlaceholderUrl, siteConfig } from '../config/siteConfig'
import { useLocale } from '../context/LocaleContext'

interface SupportModalProps {
  open: boolean
  onClose: () => void
}

export function SupportModal({ open, onClose }: SupportModalProps) {
  const { t } = useLocale()
  if (!open) return null

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg max-h-[90dvh] overflow-y-auto rounded-2xl border border-academy-border bg-academy-surface p-5 sm:p-6 shadow-2xl space-y-5"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-rose-500/15 text-rose-400 border border-rose-500/30">
              <Coffee className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">
                {t('support.title', { brand: siteConfig.brandName })}
              </h2>
              <p className="text-xs text-slate-400">{t('support.subtitle')}</p>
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

        {/* Primary Donation Channel: Lynk.id */}
        <a
          href={siteConfig.support.lynkUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/15 p-4 text-rose-100 hover:border-rose-400 hover:bg-rose-500/20 transition-colors"
        >
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold text-white">{t('support.lynk_title')}</span>
              <span className="rounded bg-black/30 px-1.5 py-0.5 text-[10px] font-semibold text-rose-200">
                {t('support.lynk_badge')}
              </span>
            </div>
            <p className="mt-1 text-xs text-rose-100/80">
              {t('support.lynk_desc')}{' '}
              <span className="font-mono underline">lynk.id/youngcuan</span>
            </p>
          </div>
          <ExternalLink className="h-4 w-4 shrink-0 text-rose-300" />
        </a>

        {/* Free Support (Star Repo) */}
        <a
          href={siteConfig.repoUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center justify-between gap-3 rounded-xl border border-academy-border bg-academy-bg px-4 py-3 text-xs text-slate-200 hover:border-academy-accent/60 transition-colors"
        >
          <span className="flex items-center gap-2 font-semibold">
            <Star className="h-4 w-4 text-academy-accent fill-academy-accent" />
            {t('support.star_github')}
          </span>
          <ExternalLink className="h-3.5 w-3.5 text-slate-400" />
        </a>

        {/* Developer Credit */}
        <div className="rounded-xl border border-academy-border bg-academy-bg/80 p-4 space-y-2.5">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Heart className="h-3.5 w-3.5 text-rose-400 fill-rose-400" />
            <span>
              {t('support.maintained_by')}{' '}
              <strong className="text-white">{siteConfig.creator.name}</strong>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <a
              href={siteConfig.creator.githubUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-surface px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
            >
              <Github className="h-3.5 w-3.5" />
              <span>GitHub (@{siteConfig.creator.githubHandle})</span>
            </a>

            <a
              href={siteConfig.creator.linkedinUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-semibold text-sky-300 hover:border-sky-400 hover:text-sky-200 transition-colors"
            >
              <Linkedin className="h-3.5 w-3.5" />
              <span>LinkedIn</span>
              {isPlaceholderUrl(siteConfig.creator.linkedinUrl) && (
                <span className="text-[10px] text-slate-400">(set URL)</span>
              )}
            </a>
          </div>
        </div>
      </div>
    </div>
  )
}
