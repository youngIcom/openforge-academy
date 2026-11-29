import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: process.env.VITE_BASE_PATH || '/',
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          'react-vendor': ['react', 'react-dom', 'react-router-dom'],
          'supabase-vendor': ['@supabase/supabase-js'],
          'markdown-vendor': [
            'react-markdown',
            'remark-gfm',
            'remark-math',
            'rehype-raw',
            'rehype-slug',
            'rehype-katex',
            'rehype-highlight',
            'highlight.js',
            'katex',
          ],
          'monaco-vendor': ['@monaco-editor/react'],
          'sentry-vendor': ['@sentry/react'],
        },
      },
    },
  },
})
