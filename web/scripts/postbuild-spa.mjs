import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const distDir = path.resolve(__dirname, '..', 'dist')
const indexHtml = path.join(distDir, 'index.html')
const notFoundHtml = path.join(distDir, '404.html')

if (fs.existsSync(indexHtml)) {
  fs.copyFileSync(indexHtml, notFoundHtml)
  console.log('[postbuild] Copied dist/index.html -> dist/404.html for SPA routing.')
} else {
  throw new Error(`Expected ${indexHtml} to exist after vite build`)
}
