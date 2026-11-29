import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: process.env.VITE_BASE_PATH || '/',
  build: {
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (!id.includes('node_modules')) return undefined
          if (
            id.includes('/react/') ||
            id.includes('/react-dom/') ||
            id.includes('/react-router') ||
            id.includes('/@remix-run/router/')
          ) {
            return 'react-vendor'
          }
          if (id.includes('/@supabase/')) {
            return 'supabase-vendor'
          }
          if (
            id.includes('/react-markdown/') ||
            id.includes('/remark-') ||
            id.includes('/rehype-') ||
            id.includes('/highlight.js/') ||
            id.includes('/katex/') ||
            id.includes('/mdast-') ||
            id.includes('/hast-') ||
            id.includes('/micromark') ||
            id.includes('/unist-')
          ) {
            return 'markdown-vendor'
          }
          if (id.includes('/@monaco-editor/')) {
            return 'monaco-vendor'
          }
          if (id.includes('/@sentry/')) {
            return 'sentry-vendor'
          }
          return undefined
        },
      },
    },
  },
})
