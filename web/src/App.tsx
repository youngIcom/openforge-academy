import { lazy, Suspense, useEffect, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { AuthModal } from './components/AuthModal'
import { Footer } from './components/Footer'
import { Navbar } from './components/Navbar'
import { SearchModal } from './components/SearchModal'
import { SupportModal } from './components/SupportModal'
import { AuthProvider } from './context/AuthContext'
import { LocaleProvider } from './context/LocaleContext'
import { ProgressProvider } from './context/ProgressContext'

const HomePage = lazy(() =>
  import('./pages/HomePage').then((m) => ({ default: m.HomePage }))
)
const CatalogPage = lazy(() =>
  import('./pages/CatalogPage').then((m) => ({ default: m.CatalogPage }))
)
const LessonPage = lazy(() =>
  import('./pages/LessonPage').then((m) => ({ default: m.LessonPage }))
)

function PageLoader() {
  return (
    <div className="flex min-h-[50vh] items-center justify-center">
      <Loader2 className="h-7 w-7 animate-spin text-academy-accent" />
    </div>
  )
}

function AppShell() {
  const [searchOpen, setSearchOpen] = useState(false)
  const [authOpen, setAuthOpen] = useState(false)
  const [supportOpen, setSupportOpen] = useState(false)
  const location = useLocation()
  const isLessonView = location.pathname.startsWith('/lesson/')

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearchOpen((prev) => !prev)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  return (
    <div className="flex min-h-screen flex-col bg-academy-bg text-slate-100">
      <Navbar
        onOpenSearch={() => setSearchOpen(true)}
        onOpenAuth={() => setAuthOpen(true)}
        onOpenSupport={() => setSupportOpen(true)}
      />

      <div className="flex-1">
        <Suspense fallback={<PageLoader />}>
          <Routes>
            <Route path="/" element={<HomePage onOpenAuth={() => setAuthOpen(true)} />} />
            <Route path="/catalog" element={<CatalogPage />} />
            <Route path="/bookmarks" element={<CatalogPage bookmarksOnly />} />
            <Route path="/lesson/:slug" element={<LessonPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </div>

      {!isLessonView && <Footer onOpenSupport={() => setSupportOpen(true)} />}

      <SearchModal open={searchOpen} onClose={() => setSearchOpen(false)} />
      <AuthModal open={authOpen} onClose={() => setAuthOpen(false)} />
      <SupportModal open={supportOpen} onClose={() => setSupportOpen(false)} />
    </div>
  )
}

export function App() {
  return (
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <AuthProvider>
        <ProgressProvider>
          <LocaleProvider>
            <AppShell />
          </LocaleProvider>
        </ProgressProvider>
      </AuthProvider>
    </BrowserRouter>
  )
}

export default App
