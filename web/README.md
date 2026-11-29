# OpenForge Academy

Free, open-source interactive learning platform for **Programming, Machine Learning, AI Engineering, and Systems**.

- **Repository:** [github.com/youngIcom/openforge-academy](https://github.com/youngIcom/openforge-academy)
- **Live Site (GitHub Pages):** [youngicom.github.io/openforge-academy](https://youngicom.github.io/openforge-academy/)
- **Flagship Curriculum:** [Machine Learning Engineering Open Book](../ml-engineering/README.md) (`48` chapters across `7` modules) — built to expand easily with additional programming and engineering paths.

## Features (Phase 1 + Phase 2)

- **48 Chapters across 7 Tracks** ingested automatically from `ml-engineering/chapters-md.txt` (including 98 local diagrams/images, KaTeX math, GFM tables, and syntax-highlighted code blocks).
- **In-Browser Python Lab (Monaco Editor + Pyodide WASM)**: 12 auto-graded ML engineering coding labs (GPU upgrade economics, Roofline intensity, Storage I/O, Ring AllReduce, SLURM batch solver, Mixed-Precision memory, 3D parallelism, MFU, Cosine LR, KV Cache, Grad Clipping, Numerical `allclose`) plus a Python scratchpad on all other chapters.
- **Interactive Concept Quizzes**: Instant-feedback quizzes across all 48 chapters with best-score persistence.
- **GitHub Codespaces Deep-Link**: One-click launch for hardware, orchestration, training, inference, and debugging chapters.
- **Local Mode + Free Supabase Cloud Sync**: Works immediately via `localStorage`, and syncs checkpoints, bookmarks, streaks, lab completions, and quiz scores when connected to Supabase.

## Local Development

```bash
cd web
npm install
npm run dev
```

`npm run dev` and `npm run build` automatically run `node scripts/build-content.mjs`, reading `../ml-engineering/chapters-md.txt` non-destructively.

## Free Student Pack Setup

### 1. Supabase Cloud Sync (Free Tier)

1. Create a free project at [supabase.com](https://supabase.com) (no credit card required).
2. Open **SQL Editor** → **New Query**, paste [`supabase/schema.sql`](./supabase/schema.sql), and run it (safe to re-run if upgrading from Phase 1).
3. *(Optional)* Enable **GitHub** under **Authentication → Providers** in Supabase.
4. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   Fill in `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY`.

### 2. GitHub Pages Deployment (GitHub Pro)

1. Push this repo to GitHub (public or private with GitHub Pro from the Student Pack).
2. In your GitHub repo, go to **Settings → Pages → Source** and select **GitHub Actions**.
3. *(Optional)* Add `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY`, and `VITE_SENTRY_DSN` in **Settings → Secrets and variables → Actions → Secrets**.
4. *(Optional)* **Custom Domain via Name.com** (free `.live` / `.app` while a student):
   - Point your domain DNS to GitHub Pages and configure it under **Settings → Pages → Custom domain**.
   - Add Actions Repository Variable `VITE_CUSTOM_DOMAIN` = `true` so `VITE_BASE_PATH` builds for `/`.
5. Push to `main` — [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) builds and publishes `web/dist`.

### 3. Optional Student Pack Add-ons

- **Imgbot**: Install the Imgbot GitHub App on your repo to automatically compress the source images in `ml-engineering/`.
- **Sentry**: Add `VITE_SENTRY_DSN` in `.env` or GitHub Actions Secrets to capture runtime/Pyodide errors.
- **SimpleAnalytics**: Set `VITE_ENABLE_ANALYTICS=true` to load privacy-friendly page analytics.
