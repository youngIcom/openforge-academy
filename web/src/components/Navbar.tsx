import {
  Bookmark,
  Cloud,
  CloudOff,
  Coffee,
  Flame,
  LayoutDashboard,
  Library,
  Loader2,
  LogIn,
  LogOut,
  Search,
  Terminal,
} from 'lucide-react'
import { Link, NavLink } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'
import { useLocale } from '../context/LocaleContext'
import { useProgress } from '../context/ProgressContext'

interface NavbarProps {
  onOpenSearch: () => void
  onOpenAuth: () => void
  onOpenSupport: () => void
}

export function Navbar({ onOpenSearch, onOpenAuth, onOpenSupport }: NavbarProps) {
  const { user, signOut } = useAuth()
  const { streak, syncState, bookmarkCount } = useProgress()
  const { locale, toggleLocale, t } = useLocale()

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
      isActive
        ? 'bg-academy-card text-academy-accent border border-academy-border'
        : 'text-slate-300 hover:text-white hover:bg-academy-card/60'
    }`

  return (
    <header className="sticky top-0 z-40 border-b border-academy-border bg-academy-surface/95 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-2 px-3 sm:gap-3 sm:px-6">
        <div className="flex min-w-0 items-center gap-3 lg:gap-5">
          <Link to="/" className="flex shrink-0 items-center gap-2 sm:gap-2.5 group">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-academy-accent text-slate-950 font-bold shadow-sm">
              <Terminal className="h-4 w-4" />
            </div>
            <div className="leading-tight">
              <span className="text-sm sm:text-base font-bold tracking-tight text-white group-hover:text-academy-accent transition-colors">
                OpenForge
              </span>
              <span className="ml-1.5 hidden sm:inline rounded bg-academy-card px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-academy-mint border border-academy-border">
                Academy
              </span>
            </div>
          </Link>

          <nav className="flex sm:flex-md items-center gap-1">
            <NavLink to="/" end className={navLinkClass}>
              <LayoutDashboard className="h-4 w-4" />
              {t('nav.dashboard')}
            </NavLink>
            <NavLink to="/catalog" className={navLinkClass}>
              <Library className="h-4 w-4" />
              {t('nav.catalog')}
            </NavLink>
            <NavLink to="/bookmarks" className={navLinkClass}>
              <Bookmark className="h-4 w-4" />
              {t('nav.bookmarks')}
              {bookmarkCount > 0 && (
                <span className="ml-0.5 rounded-full bg-academy-border px-1.5 py-0.2 text-[11px] text-slate-200">
                  {bookmarkCount}
                </span>
              )}
            </NavLink>
          </nav>
        </div>

        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2.5">
          <button
            type="button"
            onClick={onOpenSearch}
            aria-label={t('nav.search_placeholder')}
            className="flex items-center gap-2 rounded-lg border border-academy-border bg-academy-bg px-2.5 py-1.5 sm:px-3 text-sm text-slate-400 hover:border-slate-500 hover:text-slate-200 transition-colors"
          >
            <Search className="h-4 w-4" />
            <span className="hidden sm:inline">{t('nav.search_placeholder')}</span>
            <kbd className="hidden lg:inline rounded bg-academy-card px-1.5 py-0.5 text-[11px] font-mono text-slate-400 border border-academy-border">
              Ctrl K
            </kbd>
          </button>

          <div
            className="hidden sm:flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-card px-2.5 py-1.5 text-xs font-medium text-amber-300"
            title={t('nav.streak_tooltip', { longest: streak.longestStreak })}
          >
            <Flame className="h-3.5 w-3.5 fill-amber-400 text-amber-400" />
            <span>{streak.currentStreak}d</span>
          </div>

          <button
            type="button"
            onClick={toggleLocale}
            className="hidden sm:inline-flex items-center gap-1 rounded-lg border border-academy-border bg-academy-card px-2.5 py-1.5 text-xs font-semibold text-slate-300 hover:border-slate-500 hover:text-white transition-colors"
            title="Toggle language / Ganti bahasa"
          >
            {locale === 'en' ? '🇮🇩 ID' : '🇬🇧 EN'}
          </button>

          <button
            type="button"
            onClick={onOpenSupport}
            aria-label={t('nav.support')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/15 px-2.5 py-1.5 text-xs font-semibold text-rose-200 hover:bg-rose-500/25 transition-colors"
            title="Traktir / Support OpenForge Academy"
          >
            <Coffee className="h-3.5 w-3.5 text-rose-300" />
            <span className="hidden sm:inline">{t('nav.support')}</span>
          </button>

          {user ? (
            <div className="flex items-center gap-2">
              <div
                className="hidden sm:flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-card px-2.5 py-1.5 text-xs"
                title={
                  syncState === 'synced'
                    ? t('nav.synced')
                    : syncState === 'syncing'
                      ? t('nav.syncing')
                      : t('nav.sync_error')
                }
              >
                {syncState === 'syncing' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                ) : syncState === 'error' ? (
                  <CloudOff className="h-3.5 w-3.5 text-rose-400" />
                ) : (
                  <Cloud className="h-3.5 w-3.5 text-academy-mint" />
                )}
                <span className="max-w-[110px] truncate text-slate-200">
                  {(user.user_metadata?.user_name as string) ||
                    (user.user_metadata?.name as string) ||
                    user.email}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void signOut()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-academy-border bg-academy-card px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white transition-colors"
                title={t('nav.sign_out')}
              >
                <LogOut className="h-3.5 w-3.5" />
                <span className="hidden md:inline">{t('nav.sign_out')}</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={onOpenAuth}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-academy-accent px-2.5 py-1.5 sm:px-3 text-xs font-bold text-slate-950 hover:bg-yellow-300 transition-colors"
            >
              <LogIn className="h-3.5 w-3.5 shrink-0" />
              <span className="hidden xs:inline sm:inline">{t('nav.sign_in')}</span>
              <span className="sm:hidden">Sign in</span>
            </button>
          )}
        </div>
      </div>

      {/* Mobile bottom quick nav */}
      <div className="flex md:hidden items-center justify-between gap-1 overflow-x-auto border-t border-academy-border bg-academy-surface px-2 py-1.5">
        <NavLink
          to="/"
          end
          className={({ isActive }) =>
            `inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium transition-colors ${
              isActive
                ? 'bg-academy-card text-academy-accent border border-academy-border'
                : 'text-slate-300 hover:text-white'
            }`
          }
        >
          <LayoutDashboard className="h-3.5 w-3.5" />
          <span>{t('nav.dashboard')}</span>
        </NavLink>
        <NavLink
          to="/catalog"
          className={({ isActive }) =>
            `inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium transition-colors ${
              isActive
                ? 'bg-academy-card text-academy-accent border border-academy-border'
                : 'text-slate-300 hover:text-white'
            }`
          }
        >
          <Library className="h-3.5 w-3.5" />
          <span>{t('nav.catalog')}</span>
        </NavLink>
        <NavLink
          to="/bookmarks"
          className={({ isActive }) =>
            `inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium transition-colors ${
              isActive
                ? 'bg-academy-card text-academy-accent border border-academy-border'
                : 'text-slate-300 hover:text-white'
            }`
          }
        >
          <Bookmark className="h-3.5 w-3.5" />
          <span>{t('nav.bookmarks')}</span>
        </NavLink>
        <button
          type="button"
          onClick={toggleLocale}
          className="inline-flex shrink-0 items-center rounded-lg border border-academy-border bg-academy-card px-2 py-1 text-xs font-semibold text-slate-300"
          aria-label="Toggle language"
        >
          {locale === 'en' ? '🇮🇩' : '🇬🇧'}
        </button>
      </div>
    </header>
  )
}
