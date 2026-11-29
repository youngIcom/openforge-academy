import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import 'katex/dist/katex.min.css'
import 'highlight.js/styles/github-dark.css'
import App from './App'
import { initMonitoring } from './lib/monitoring'
import './index.css'

initMonitoring()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
)
