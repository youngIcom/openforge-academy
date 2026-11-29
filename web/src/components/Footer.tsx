import { Coffee, Github, Heart, Linkedin } from 'lucide-react'
import { isPlaceholderUrl, siteConfig } from '../config/siteConfig'
import { useLocale } from '../context/LocaleContext'

interface FooterProps {
  onOpenSupport: () => void
}

export function Footer({ onOpenSupport }: FooterProps) {
  const { t } = useLocale()

interface FooterProps {
  onOpenSupport: () => void
}

export function Footer({ onOpenSupport }: FooterProps) {
  return (
    <footer className="mt-12 border-t border-academy-border bg-academy-surface/70">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-6 px-4 py-8 sm:px-6 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1.5 max-w-xl">
          <p className="text-sm font-bold text-white">{t('footer.brandName')}</p>
          <p className="text-xs text-slate-400 leading-relaxed">
            Free, open-source interactive learning platform for Programming, Machine Learning, and
            AI Engineering. Flagship ML curriculum sourced from Stas Bekman&apos;s{' '}
            <a
              href="https://github.com/stas00/ml-engineering"
              target="_blank"
              rel="noopener noreferrer"
              className="text-sky-400 hover:underline"
            >
              Machine Learning Engineering Open Book
            </a>
            .
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-xs text-slate-400 mr-1">
            <span>Built with</span>
            <Heart className="h-3.5 w-3.5 fill-rose-400 text-rose-400" />
            <span>by</span>
            <span className="font-semibold text-white">{t('footer.creator_name')}</span>
          </div>

          <a
            href={siteConfig.creator.githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-bg px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
          >
            <Github className="h-3.5 w-3.5" />
            <span>GitHub (@{t('footer.creator.githubHandle')})</span>
          </a>

          <a
            href={siteConfig.creator.linkedinUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-bg px-3 py-1.5 text-xs font-medium text-sky-300 hover:border-sky-400/60 hover:text-sky-200 transition-colors"
          >
            <Linkedin className="h-3.5 w-3.5" />
            <span>{t('footer.creator.linkedin')}</span>
            {isPlaceholderUrl(siteConfig.creator.linkedinUrl) && (
              <span className="text-[10px] text-slate-400">(set URL)</span>
            )}
          </a>
        </div>

        <button
          type="button"
          onClick={onOpenSupport}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-200 hover:bg-rose-500/25 transition-colors"
        >
          <Coffee className="h-3.5 w-3.5 text-rose-300" />
          {t('footer.traktir / Support')}
        </button>

        {/* Developer Credit */}
        <div className="rounded-xl border border-academy-border bg-academy-bg/80 p-4 space-y-2.5">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Heart className="h-3.5 w-3.5 text-rose-400 fill-rose-400" />
            <span>
              Developed &amp; maintained by{' '}
              <strong className="text-white">{t('footer.creator_name')}</strong>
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
    </footer>
  )
}
