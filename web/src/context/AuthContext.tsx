import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react'
import type { Session, User } from '@supabase/supabase-js'
import { isSupabaseConfigured, supabase } from '../lib/supabase'

interface AuthActionResult {
  error: string | null
  message?: string
}

interface AuthContextValue {
  user: User | null
  session: Session | null
  loading: boolean
  isSupabaseConfigured: boolean
  signInWithGitHub: () => Promise<AuthActionResult>
  signInWithEmail: (email: string, password: string) => Promise<AuthActionResult>
  signUpWithEmail: (email: string, password: string) => Promise<AuthActionResult>
  signOut: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null)
  const [loading, setLoading] = useState<boolean>(isSupabaseConfigured)

  useEffect(() => {
    if (!supabase) {
      setLoading(false)
      return
    }

    let mounted = true

    supabase.auth
      .getSession()
      .then(({ data }) => {
        if (!mounted) return
        setSession(data.session ?? null)
        setLoading(false)
      })
      .catch(() => {
        if (!mounted) return
        setLoading(false)
      })

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      setSession(nextSession)
      setLoading(false)
    })

    return () => {
      mounted = false
      subscription.unsubscribe()
    }
  }, [])

  const signInWithGitHub = async (): Promise<AuthActionResult> => {
    if (!supabase) {
      return { error: 'Supabase is not configured yet. Add VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY in .env.' }
    }
    const base = import.meta.env.BASE_URL || '/'
    const redirectTo = `${window.location.origin}${base}`
    const { error } = await supabase.auth.signInWithOAuth({
      provider: 'github',
      options: { redirectTo },
    })
    return { error: error ? error.message : null }
  }

  const signInWithEmail = async (
    email: string,
    password: string
  ): Promise<AuthActionResult> => {
    if (!supabase) {
      return { error: 'Supabase is not configured yet.' }
    }
    const { error } = await supabase.auth.signInWithPassword({ email, password })
    return { error: error ? error.message : null }
  }

  const signUpWithEmail = async (
    email: string,
    password: string
  ): Promise<AuthActionResult> => {
    if (!supabase) {
      return { error: 'Supabase is not configured yet.' }
    }
    const base = import.meta.env.BASE_URL || '/'
    const { data, error } = await supabase.auth.signUp({
      email,
      password,
      options: {
        emailRedirectTo: `${window.location.origin}${base}`,
      },
    })
    if (error) return { error: error.message }
    if (!data.session) {
      return {
        error: null,
        message: 'Check your email inbox to confirm your account before signing in.',
      }
    }
    return { error: null }
  }

  const signOut = async () => {
    if (!supabase) return
    await supabase.auth.signOut()
  }

  return (
    <AuthContext.Provider
      value={{
        user: session?.user ?? null,
        session,
        loading,
        isSupabaseConfigured,
        signInWithGitHub,
        signInWithEmail,
        signUpWithEmail,
        signOut,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext)
  if (!ctx) {
    throw new Error('useAuth must be used inside an AuthProvider')
  }
  return ctx
}
