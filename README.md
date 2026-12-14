# OpenForge Academy

Free, open-source interactive learning platform for **Programming, Machine Learning, AI Engineering, and Systems**.

- **Repository:** [github.com/youngIcom/openforge-academy](https://github.com/youngIcom/openforge-academy)
- **Live Site (GitHub Pages):** [youngicom.github.io/openforge-academy](https://youngicom.github.io/openforge-academy/)

## Key Features

- **Multi-Course Bilingual Curriculum (EN & ID):**
  - *Deep Learning Specialization (Andrew Ng)* — 6 bilingual chapters.
  - *Machine Learning & AI Engineering* — 48 chapters across 7 production LLM/VLM tracks.
  - *Practical Deep Learning Handbook* — 6 bilingual chapters covering foundations, architectures, TF/Keras/PyTorch/Scikit-learn, Vision, NLP, and best practices.
  - *Object Detection Evaluation & Diagnosis (YOLO)* — 4 bilingual chapters covering IoU/mAP, edge FPS benchmarking, overfitting/imbalance diagnosis, and 5 robot vision mini cases.
- **In-Browser Python Labs (Monaco Editor + Pyodide WASM):** Auto-graded coding labs plus a live Python scratchpad on every chapter, running 100% client-side.
- **Interactive Concept Quizzes:** Instant-feedback bilingual quizzes across all chapters with best-score tracking.
- **GitHub Codespaces Integration:** One-click launch for heavy GPU, SLURM, and multi-file CLI chapters.
- **Local Mode + Free Supabase Cloud Sync:** Automatic `localStorage` persistence out of the box, with optional GitHub/Email login and cross-device progress sync via Supabase.

## Repository Structure

```text
.
├── .github/workflows/deploy.yml   # GitHub Pages CI/CD deployment
├── Andrew-NG-Notes/               # Deep Learning Specialization (EN)
├── practical-deep-learning/       # Practical Deep Learning Handbook (EN)
├── cv-object-detection/           # Object Detection Evaluation & Diagnosis (EN)
├── content-id/                    # Indonesian (ID) Markdown translations
├── ml-engineering/                # Flagship ML Engineering curriculum & assets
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
