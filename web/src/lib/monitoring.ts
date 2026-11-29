import * as Sentry from '@sentry/react'

let initialized = false

export function initMonitoring(): void {
  if (initialized) return
  initialized = true

  const sentryDsn = import.meta.env.VITE_SENTRY_DSN as string | undefined
  if (sentryDsn && !sentryDsn.includes('your-sentry-dsn')) {
    Sentry.init({
      dsn: sentryDsn,
      tracesSampleRate: 0.1,
    })
  }

  const enableAnalytics = import.meta.env.VITE_ENABLE_ANALYTICS === 'true'
  if (enableAnalytics && typeof document !== 'undefined') {
    const script = document.createElement('script')
    script.src = 'https://scripts.simpleanalyticscdn.com/latest.js'
    script.async = true
    script.defer = true
    document.head.appendChild(script)
  }
}
