import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { en, type TranslationKey } from '../locales/en'
import { id } from '../locales/id'

export type Locale = 'en' | 'id'

interface LocaleContextValue {
  locale: Locale
  setLocale: (locale: Locale) => void
  toggleLocale: () => void
  t: (key: TranslationKey | string, vars?: Record<string, string | number>) => string
}

const STORAGE_KEY = 'mle_academy_locale'

const translations: Record<Locale, Record<string, string>> = {
  en,
  id,
}

const LocaleContext = createContext<LocaleContextValue | undefined>(undefined)

export function LocaleProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY)
      if (saved === 'en' || saved === 'id') return saved
    } catch {
      // ignore
    }
    return 'id' // Default to 'id' as requested by user
  })

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, locale)
      document.documentElement.lang = locale
    } catch {
      // ignore
    }
  }, [locale])

  const setLocale = (next: Locale) => {
    setLocaleState(next)
  }

  const toggleLocale = () => {
    setLocaleState((prev) => (prev === 'en' ? 'id' : 'en'))
  }

  const t = (key: TranslationKey | string, vars?: Record<string, string | number>): string => {
    const table = translations[locale] || translations.en
    let str = table[key] ?? translations.en[key] ?? key
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        str = str.replaceAll(`{${k}}`, String(v))
      }
    }
    return str
  }

  return (
    <LocaleContext.Provider value={{ locale, setLocale, toggleLocale, t }}>
      {children}
    </LocaleContext.Provider>
  )
}

export function useLocale(): LocaleContextValue {
  const ctx = useContext(LocaleContext)
  if (!ctx) {
    throw new Error('useLocale must be used within LocaleProvider')
  }
  return ctx
}
