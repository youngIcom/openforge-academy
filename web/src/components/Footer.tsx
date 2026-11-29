import { Coffee, Github, Heart, Linkedin, MessageSquarePlus } from 'lucide-react'
import { Link } from 'react-router-dom'
import { siteConfig } from '../config/siteConfig'
import { useLocale } from '../context/LocaleContext'

interface FooterProps {
  onOpenSupport: () => void
}

export function Footer({ onOpenSupport }: FooterProps) {
  const { t } = useLocale()

  return (
    <footer className="mt-12 border-t border-academy-border bg-academy-surface/70">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-6 px-4 py-8 sm:px-6 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1.5 max-w-xl">
          <p className="text-sm font-bold text-white">{siteConfig.brandName}</p>
          <p className="text-xs text-slate-400 leading-relaxed">
            {t('footer.tagline')}{' '}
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
            <span>{t('footer.built_with')}</span>
            <Heart className="h-3.5 w-3.5 fill-rose-400 text-rose-400" />
            <span>{t('footer.by')}</span>
            <span className="font-semibold text-white">{siteConfig.creator.name}</span>
          </div>

          <a
            href={siteConfig.creator.githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-bg px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
            title="Developer GitHub"
          >
            <Github className="h-3.5 w-3.5" />
            <span>GitHub</span>
          </a>

          <a
            href={siteConfig.creator.linkedinUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-bg px-3 py-1.5 text-xs font-medium text-sky-300 hover:border-sky-400/60 hover:text-sky-200 transition-colors"
            title="Developer LinkedIn"
          >
            <Linkedin className="h-3.5 w-3.5" />
            <span>LinkedIn</span>
          </a>

          <Link
            to="/#community-feedback"
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 transition-colors"
          >
            <MessageSquarePlus className="h-3.5 w-3.5 text-indigo-300" />
            <span>{t('footer.feedback_btn')}</span>
          </Link>

          <button
            type="button"
            onClick={onOpenSupport}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-200 hover:bg-rose-500/25 transition-colors"
          >
            <Coffee className="h-3.5 w-3.5 text-rose-300" />
            <span>{t('footer.support_btn')}</span>
          </button>
        </div>
      </div>
    </footer>
  )
}
