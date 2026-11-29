# OpenForge Academy

Free, open-source interactive learning platform for **Programming, Machine Learning, AI Engineering, and Systems**.

- **Repository:** [github.com/youngIcom/openforge-academy](https://github.com/youngIcom/openforge-academy)
- **Live Site (GitHub Pages):** [youngicom.github.io/openforge-academy](https://youngicom.github.io/openforge-academy/)

## Key Features

- **Structured Tracks & 48 Interactive Chapters:** Flagship *Machine Learning & AI Engineering* curriculum covering GPU hardware, SLURM/Kubernetes orchestration, distributed training, inference math, and debugging — designed to expand with additional Programming & Systems paths.
- **In-Browser Python Labs (Monaco Editor + Pyodide WASM):** 12 auto-graded ML engineering coding labs plus a live Python scratchpad on every chapter, running 100% client-side.
- **Interactive Concept Quizzes:** Instant-feedback quizzes across all 48 chapters with best-score tracking.
- **GitHub Codespaces Integration:** One-click launch for heavy GPU, SLURM, and multi-file CLI chapters.
- **Local Mode + Free Supabase Cloud Sync:** Automatic `localStorage` persistence out of the box, with optional GitHub/Email login and cross-device progress sync via Supabase.

## Repository Structure

```text
.
├── .github/workflows/deploy.yml   # GitHub Pages CI/CD deployment
├── ml-engineering/                # Flagship open curriculum source & assets
└── web/                           # React + TypeScript + Vite + Pyodide web app
```

## Quick Start

```bash
cd web
npm install
npm run dev
```

For Supabase Cloud Sync, GitHub OAuth, custom domain setup, and optional monitoring hooks, see [web/README.md](./web/README.md).

## Attribution

Flagship Machine Learning Engineering curriculum sourced from Stas Bekman's [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) in [`ml-engineering/`](./ml-engineering/README.md).
