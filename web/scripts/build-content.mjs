import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import GithubSlugger from 'github-slugger'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const WEB_ROOT = path.resolve(__dirname, '..')
const REPO_ROOT = path.resolve(WEB_ROOT, '..')
const ML_ENG_ROOT = path.join(REPO_ROOT, 'ml-engineering')
const ANDREW_NG_ROOT = path.join(REPO_ROOT, 'Andrew-NG-Notes')
const DL_HANDBOOK_ROOT = path.join(REPO_ROOT, 'practical-deep-learning')
const CV_DETECTION_ROOT = path.join(REPO_ROOT, 'cv-object-detection')
const CONTENT_ID_DIR = path.join(REPO_ROOT, 'content-id')
const GENERATED_DIR = path.join(WEB_ROOT, 'src', 'generated')
const LESSONS_OUT_DIR = path.join(WEB_ROOT, 'public', 'content-lessons')
const ASSETS_OUT_DIR = path.join(WEB_ROOT, 'public', 'content-assets')

const COURSE_DEFINITIONS = [
  {
    id: 'deep-learning-andrew-ng',
    order: 1,
    title: 'Deep Learning Specialization (Andrew Ng)',
    titleId: 'Spesialisasi Deep Learning (Andrew Ng)',
    subtitle:
      'Core neural networks, regularization, ML project strategy, CNNs, and sequence models.',
    subtitleId:
      'Dasar neural network, regularisasi, strategi proyek ML, CNN, dan sequence models.',
    level: 'Beginner → Intermediate',
    levelId: 'Pemula → Menengah',
    attribution: 'Andrew Ng / DeepLearning.ai Notes (ashishpatel26/Andrew-NG-Notes)',
    repoUrl: 'https://github.com/ashishpatel26/Andrew-NG-Notes',
  },
  {
    id: 'ml-engineering',
    order: 2,
    title: 'Machine Learning & AI Engineering',
    titleId: 'Machine Learning & AI Engineering',
    subtitle:
      'Production LLM/VLM systems: GPU hardware, SLURM orchestration, distributed training, and inference.',
    subtitleId:
      'Sistem LLM/VLM produksi: hardware GPU, orkestrasi SLURM, distributed training, dan inferensi.',
    level: 'Intermediate → Advanced',
    levelId: 'Menengah → Mahir',
    attribution: 'Stas Bekman — Machine Learning Engineering Open Book',
    repoUrl: 'https://github.com/stas00/ml-engineering',
  },
  {
    id: 'practical-deep-learning',
    order: 3,
    title: 'Practical Deep Learning Handbook',
    titleId: 'Panduan Praktis Deep Learning',
    subtitle:
      'Beginner-friendly guide to neural networks, MLP/CNN/RNN/LSTM/GAN/Transformers, TF/Keras/PyTorch, Vision, NLP, and best practices.',
    subtitleId:
      'Panduan lengkap pemula: neural network, MLP/CNN/RNN/LSTM/GAN/Transformer, TF/Keras/PyTorch, Vision, NLP, dan praktik terbaik.',
    level: 'Beginner → Intermediate',
    levelId: 'Pemula → Menengah',
    attribution: 'OpenForge Academy Curated Synthesis (inspired by Tim Datasans Deep Learning Cheatsheet)',
    repoUrl: 'https://github.com/youngIcom/openforge-academy',
  },
  {
    id: 'cv-object-detection',
    order: 4,
    title: 'Object Detection Evaluation & Diagnosis (YOLO)',
    titleId: 'Evaluasi & Diagnosis Deteksi Objek (YOLO)',
    subtitle:
      'Measure IoU, mAP, confusion matrices, and edge FPS; diagnose underfitting, overfitting, imbalance, and 5 robot vision mini cases.',
    subtitleId:
      'Mengukur IoU, mAP, confusion matrix, dan FPS edge; mendiagnosis underfitting, overfitting, imbalance, serta 5 studi kasus robot visi.',
    level: 'Intermediate',
    levelId: 'Menengah',
    attribution: 'OpenForge Academy Computer Vision Lab (adapted from RET503 Object Detection Evaluation)',
    repoUrl: 'https://github.com/youngIcom/openforge-academy',
  },
]

const TRACK_DEFINITIONS = [
  {
    id: 'foundations',
    courseId: 'ml-engineering',
    order: 1,
    title: 'Foundations & Strategy',
    titleId: 'Fondasi & Strategi',
    subtitle: 'Big-picture ML engineering mindset, cloud selection, and GPU upgrade economics.',
    subtitleId: 'Pola pikir ML engineering, pemilihan cloud, dan ekonomi upgrade GPU.',
    icon: 'Compass',
    accentColor: 'amber',
  },
  {
    id: 'hardware',
    courseId: 'ml-engineering',
    order: 2,
    title: 'Hardware & Infrastructure',
    titleId: 'Hardware & Infrastruktur',
    subtitle:
      'Accelerators (NVIDIA/AMD), CPUs, memory hierarchy, storage I/O, and high-speed networking.',
    subtitleId:
      'Akselerator (NVIDIA/AMD), CPU, hierarki memori, I/O penyimpanan, dan jaringan berkecepatan tinggi.',
    icon: 'Cpu',
    accentColor: 'sky',
  },
  {
    id: 'orchestration',
    courseId: 'ml-engineering',
    order: 3,
    title: 'Cluster Orchestration',
    titleId: 'Orkestrasi Klaster',
    subtitle: 'SLURM administration, job launchers, cluster performance, and Kubernetes workflows.',
    subtitleId: 'Administrasi SLURM, peluncur job, performa klaster, dan alur kerja Kubernetes.',
    icon: 'Server',
    accentColor: 'indigo',
  },
  {
    id: 'training',
    courseId: 'ml-engineering',
    order: 4,
    title: 'Model Training',
    titleId: 'Pelatihan Model',
    subtitle:
      'Parallelism, dtypes, hyperparameters, fault tolerance, instabilities, and checkpoints.',
    subtitleId:
      'Paralelisme, dtype presisi, hyperparameter, toleransi kesalahan, instabilitas, dan checkpoint.',
    icon: 'Flame',
    accentColor: 'emerald',
  },
  {
    id: 'inference',
    courseId: 'ml-engineering',
    order: 5,
    title: 'Model Inference',
    titleId: 'Inferensi Model',
    subtitle: 'KV cache sizing, throughput vs. latency tradeoffs, and serving architectures.',
    subtitleId: 'Ukuran KV cache, kompromi throughput vs. latensi, dan arsitektur serving.',
    icon: 'Zap',
    accentColor: 'yellow',
  },
  {
    id: 'development',
    courseId: 'ml-engineering',
    order: 6,
    title: 'Debugging & Testing',
    titleId: 'Debugging & Pengujian',
    subtitle: 'PyTorch & NCCL troubleshooting, tiny synthetic models, and test automation.',
    subtitleId: 'Troubleshooting PyTorch & NCCL, model sintetis kecil, dan otomasi pengujian.',
    icon: 'Bug',
    accentColor: 'rose',
  },
  {
    id: 'resources',
    courseId: 'ml-engineering',
    order: 7,
    title: 'Resources & Appendices',
    titleId: 'Sumber Daya & Lampiran',
    subtitle: 'Chronicles, lessons learned, contributors, and ebook build tooling.',
    subtitleId: 'Kronik pelatihan, pelajaran penting, kontributor, dan alat pembuat ebook.',
    icon: 'BookOpen',
    accentColor: 'violet',
  },
  {
    id: 'deep-learning',
    courseId: 'deep-learning-andrew-ng',
    order: 8,
    title: 'Deep Learning Specialization',
    titleId: 'Spesialisasi Deep Learning',
    subtitle:
      'Andrew Ng Deep Learning Specialization notes: Neural Nets, Tuning, Structuring, CNNs & RNNs.',
    subtitleId:
      'Catatan Spesialisasi Deep Learning Andrew Ng: Neural Net, Tuning, Strategi ML, CNN & RNN.',
    icon: 'Brain',
    accentColor: 'cyan',
  },
  {
    id: 'dl-handbook',
    courseId: 'practical-deep-learning',
    order: 9,
    title: 'Practical Deep Learning Guide',
    titleId: 'Panduan Praktis Deep Learning',
    subtitle:
      'Core concepts, model architectures, Python frameworks, Vision, NLP, and tuning workflows.',
    subtitleId:
      'Konsep dasar, arsitektur model, framework Python, Vision, NLP, dan alur optimasi.',
    icon: 'Layers',
    accentColor: 'teal',
  },
  {
    id: 'cv-detection-eval',
    courseId: 'cv-object-detection',
    order: 10,
    title: 'Object Detection Evaluation & Diagnosis',
    titleId: 'Evaluasi & Diagnosis Deteksi Objek',
    subtitle:
      'IoU, PR curves, mAP, latency benchmarking, overfitting/imbalance diagnosis, and 5 robot vision cases.',
    subtitleId:
      'IoU, kurva PR, mAP, benchmark latency, diagnosis overfitting/imbalance, dan 5 kasus robot visi.',
    icon: 'ScanSearch',
    accentColor: 'orange',
  },
]

const ANDREW_NG_CHAPTERS = [
  {
    relPath: 'README.md',
    slug: 'dl-overview',
    titleOverride: 'Deep Learning Specialization — Overview & Lectures',
    difficulty: 'Beginner',
  },
  {
    relPath: 'andrewng-p-1-neural-network-deep-learning.md',
    slug: 'dl-part-1-neural-networks',
    titleOverride: 'Part 1: Neural Networks and Deep Learning',
    difficulty: 'Beginner',
  },
  {
    relPath: 'andrewng-p-2-improving-deep-learning-network.md',
    slug: 'dl-part-2-improving-dnns',
    titleOverride: 'Part 2: Improving Deep Neural Networks (Tuning & Regularization)',
    difficulty: 'Intermediate',
  },
  {
    relPath: 'andrewng-p-3-structuring-ml-projects.md',
    slug: 'dl-part-3-structuring-ml',
    titleOverride: 'Part 3: Structuring Machine Learning Projects',
    difficulty: 'Intermediate',
  },
  {
    relPath: 'andrewng-p-4-convolutional-neural-network.md',
    slug: 'dl-part-4-cnns',
    titleOverride: 'Part 4: Convolutional Neural Networks (CNN)',
    difficulty: 'Intermediate',
  },
  {
    relPath: 'andrewng-p-5-sequence-models.md',
    slug: 'dl-part-5-sequence-models',
    titleOverride: 'Part 5: Sequence Models (RNN, LSTM & Attention)',
    difficulty: 'Advanced',
  },
]

const DL_HANDBOOK_CHAPTERS = [
  {
    relPath: '01-foundations.md',
    slug: 'dlh-foundations',
    difficulty: 'Beginner',
  },
  {
    relPath: '02-architectures.md',
    slug: 'dlh-architectures',
    difficulty: 'Beginner',
  },
  {
    relPath: '03-frameworks.md',
    slug: 'dlh-frameworks',
    difficulty: 'Beginner',
  },
  {
    relPath: '04-computer-vision.md',
    slug: 'dlh-computer-vision',
    difficulty: 'Intermediate',
  },
  {
    relPath: '05-nlp.md',
    slug: 'dlh-nlp',
    difficulty: 'Intermediate',
  },
  {
    relPath: '06-best-practices.md',
    slug: 'dlh-best-practices',
    difficulty: 'Intermediate',
  },
]

const CV_DETECTION_CHAPTERS = [
  {
    relPath: '01-detection-metrics.md',
    slug: 'cv-detection-metrics',
    difficulty: 'Intermediate',
  },
  {
    relPath: '02-inference-benchmarking.md',
    slug: 'cv-inference-benchmarking',
    difficulty: 'Intermediate',
  },
  {
    relPath: '03-diagnosis-regularization.md',
    slug: 'cv-diagnosis-regularization',
    difficulty: 'Intermediate',
  },
  {
    relPath: '04-diagnostic-mini-cases.md',
    slug: 'cv-diagnostic-mini-cases',
    difficulty: 'Intermediate',
  },
]

const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.svg', '.gif', '.webp'])

function assignMlEngTrack(relPath) {
  if (relPath === 'README.md' || relPath.startsWith('insights/')) return 'foundations'
  if (
    relPath.startsWith('compute/') ||
    relPath.startsWith('storage/') ||
    relPath.startsWith('network/')
  ) {
    return 'hardware'
  }
  if (relPath.startsWith('orchestration/')) return 'orchestration'
  if (relPath.startsWith('training/')) return 'training'
  if (relPath.startsWith('inference/')) return 'inference'
  if (relPath.startsWith('debug/') || relPath.startsWith('testing/')) return 'development'
  return 'resources'
}

function assignMlEngDifficulty(relPath, trackId) {
  const advancedExact = new Set([
    'compute/accelerator/nvidia/debug.md',
    'compute/accelerator/amd/debug.md',
    'compute/accelerator/amd/performance.md',
    'network/exposed-communication.md',
    'orchestration/slurm/performance.md',
    'debug/pytorch.md',
  ])
  if (advancedExact.has(relPath)) return 'Advanced'

  if (trackId === 'training' || trackId === 'inference') {
    const intermediateTraining = new Set([
      'training/README.md',
      'training/dtype.md',
      'training/datasets.md',
      'training/hparams.md',
    ])
    return intermediateTraining.has(relPath) ? 'Intermediate' : 'Advanced'
  }

  if (trackId === 'foundations' || trackId === 'resources') {
    if (relPath === 'insights/when-to-upgrade-gpus/README.md') return 'Intermediate'
    return 'Beginner'
  }

  return 'Intermediate'
}

function makeMlEngSlug(relPath) {
  if (relPath === 'README.md') return 'overview'
  const cleaned = relPath.replace(/\/README\.md$/i, '').replace(/\.md$/i, '')
  return cleaned.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
}

function stripInlineMarkdown(text) {
  return text
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/<[^>]+>/g, '')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/__([^_]+)__/g, '$1')
    .replace(/\*([^*]+)\*/g, '$1')
    .replace(/_([^_]+)_/g, '$1')
    .replace(/\s+/g, ' ')
    .trim()
}

function extractTitle(markdown, relPath) {
  const lines = markdown.split(/\r?\n/)
  let inFence = false
  for (const line of lines) {
    if (/^(```|~~~)/.test(line.trim())) {
      inFence = !inFence
      continue
    }
    if (inFence) continue
    const match = line.match(/^#\s+(.+)$/)
    if (match) {
      return stripInlineMarkdown(match[1])
    }
  }
  return relPath === 'README.md'
    ? 'Machine Learning Engineering Open Book'
    : path.posix.basename(relPath, '.md')
}

function stripLeadingH1(markdown) {
  const lines = markdown.split(/\r?\n/)
  let inFence = false
  for (let i = 0; i < Math.min(lines.length, 15); i++) {
    const trimmed = lines[i].trim()
    if (/^(```|~~~)/.test(trimmed)) {
      inFence = !inFence
      continue
    }
    if (inFence) continue
    if (/^#\s+.+$/.test(trimmed)) {
      lines.splice(i, 1)
      if (lines[i] !== undefined && lines[i].trim() === '') {
        lines.splice(i, 1)
      }
      return lines.join('\n')
    }
  }
  return markdown
}

function extractExcerpt(markdown, fallback) {
  const lines = markdown.split(/\r?\n/)
  let inFence = false
  let inComment = false
  const para = []

  for (const raw of lines) {
    const line = raw.trim()
    if (line.startsWith('<!--')) {
      if (!line.includes('-->')) inComment = true
      continue
    }
    if (inComment) {
      if (line.includes('-->')) inComment = false
      continue
    }
    if (/^(```|~~~)/.test(line)) {
      inFence = !inFence
      if (para.length > 0) break
      continue
    }
    if (inFence) continue

    if (!line) {
      if (para.length > 0) break
      continue
    }

    if (
      line.startsWith('#') ||
      line.startsWith('![') ||
      line.startsWith('<img') ||
      line.startsWith('<a ') ||
      line.startsWith('|') ||
      line.startsWith('---') ||
      line.startsWith('***') ||
      line.startsWith('>') ||
      line.startsWith('* ') ||
      line.startsWith('- ')
    ) {
      if (para.length > 0) break
      continue
    }

    para.push(line)
  }

  const clean = stripInlineMarkdown(para.join(' '))
  if (!clean) return fallback
  return clean.length > 190 ? clean.slice(0, 187).trimEnd() + '...' : clean
}

function extractHeadings(markdown) {
  const slugger = new GithubSlugger()
  const lines = markdown.split(/\r?\n/)
  let inFence = false
  const h2Headings = []

  for (const line of lines) {
    const trimmed = line.trim()
    if (/^(```|~~~)/.test(trimmed)) {
      inFence = !inFence
      continue
    }
    if (inFence) continue

    const match = line.match(/^(#{1,6})\s+(.+?)\s*#*\s*$/)
    if (!match) continue
    const level = match[1].length
    const title = stripInlineMarkdown(match[2])
    if (!title) continue
    const id = slugger.slug(title)
    if (level === 2) {
      h2Headings.push({ id, title })
    }
  }
  return h2Headings
}

function countWords(markdown) {
  const plain = markdown
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/[#*_`[\]()>|~-]/g, ' ')
  return plain.trim().split(/\s+/).filter(Boolean).length
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true })
}

function copyLocalImage(contentRoot, relFilePath, rawSrc, copiedAssets, missingAssets) {
  const cleanedSrc = rawSrc.trim().replace(/^<|>$/g, '')
  if (
    !cleanedSrc ||
    cleanedSrc.startsWith('http://') ||
    cleanedSrc.startsWith('https://') ||
    cleanedSrc.startsWith('data:') ||
    cleanedSrc.startsWith('#')
  ) {
    return null
  }

  const [pathOnly] = cleanedSrc.split(/[?#]/)
  const dir = path.posix.dirname(relFilePath)
  const resolved = path.posix.normalize(dir === '.' ? pathOnly : path.posix.join(dir, pathOnly))
  const ext = path.posix.extname(resolved).toLowerCase()
  if (!IMAGE_EXTENSIONS.has(ext)) {
    return null
  }

  const srcDiskPath = path.join(contentRoot, resolved)
  if (!fs.existsSync(srcDiskPath) || !fs.statSync(srcDiskPath).isFile()) {
    missingAssets.push({ chapter: relFilePath, src: rawSrc, resolved })
    return null
  }

  if (!copiedAssets.has(resolved)) {
    const destDiskPath = path.join(ASSETS_OUT_DIR, resolved)
    ensureDir(path.dirname(destDiskPath))
    fs.copyFileSync(srcDiskPath, destDiskPath)
    copiedAssets.add(resolved)
  }

  return `content-assets/${resolved}`
}

function resolveLink({
  contentRoot,
  repoBaseUrl,
  relFilePath,
  rawHref,
  pathToSlug,
  githubBlobPrefix,
}) {
  const trimmed = rawHref.trim()
  if (!trimmed || trimmed.startsWith('mailto:') || trimmed.startsWith('#')) {
    return rawHref
  }

  // Rewrite GitHub links pointing to ingested course chapters back to internal /lesson/ routes
  if (githubBlobPrefix && trimmed.startsWith(githubBlobPrefix)) {
    const sub = trimmed.slice(githubBlobPrefix.length)
    const hashIdx = sub.indexOf('#')
    const pathPart = (hashIdx >= 0 ? sub.slice(0, hashIdx) : sub).replace(/^\/+/, '')
    const anchor = hashIdx >= 0 ? sub.slice(hashIdx + 1) : ''
    if (pathToSlug.has(pathPart)) {
      return `/lesson/${pathToSlug.get(pathPart)}${anchor ? `#${anchor}` : ''}`
    }
    return rawHref
  }

  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    return rawHref
  }

  const hashIdx = trimmed.indexOf('#')
  const pathPart = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed
  const anchor = hashIdx >= 0 ? trimmed.slice(hashIdx + 1) : ''
  if (!pathPart) return rawHref

  const dir = path.posix.dirname(relFilePath)
  let resolved = path.posix.normalize(dir === '.' ? pathPart : path.posix.join(dir, pathPart))
  resolved = resolved.replace(/\/$/, '')

  const candidates = [resolved, `${resolved}.md`, `${resolved}/README.md`]
  for (const candidate of candidates) {
    if (pathToSlug.has(candidate)) {
      return `/lesson/${pathToSlug.get(candidate)}${anchor ? `#${anchor}` : ''}`
    }
  }

  const diskCandidate = path.join(contentRoot, resolved)
  const isDir = fs.existsSync(diskCandidate) && fs.statSync(diskCandidate).isDirectory()
  const ghMode = isDir ? 'tree' : 'blob'
  return `${repoBaseUrl}/${ghMode}/master/${resolved}${anchor ? `#${anchor}` : ''}`
}

function transformMarkdown({
  markdown,
  contentRoot,
  repoBaseUrl,
  relFilePath,
  pathToSlug,
  githubBlobPrefix,
  copiedAssets,
  missingAssets,
}) {
  const lines = markdown.split(/\r?\n/)
  let inFence = false
  const outLines = []

  for (const line of lines) {
    const trimmed = line.trim()
    if (/^(```|~~~)/.test(trimmed)) {
      inFence = !inFence
      outLines.push(line)
      continue
    }
    if (inFence) {
      outLines.push(line)
      continue
    }

    let updated = line.replace(
      /(<img\b[^>]*?\bsrc=["'])([^"']+)(["'][^>]*>)/gi,
      (full, prefix, src, suffix) => {
        const rewritten = copyLocalImage(contentRoot, relFilePath, src, copiedAssets, missingAssets)
        return rewritten ? `${prefix}${rewritten}${suffix}` : full
      }
    )

    updated = updated.replace(
      /!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g,
      (full, alt, src, title) => {
        const rewritten = copyLocalImage(contentRoot, relFilePath, src, copiedAssets, missingAssets)
        if (!rewritten) return full
        return title ? `![${alt}](${rewritten} "${title}")` : `![${alt}](${rewritten})`
      }
    )

    updated = updated.replace(
      /(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g,
      (full, text, href, title) => {
        const rewritten = resolveLink({
          contentRoot,
          repoBaseUrl,
          relFilePath,
          rawHref: href,
          pathToSlug,
          githubBlobPrefix,
        })
        if (rewritten === href) return full
        return title ? `[${text}](${rewritten} "${title}")` : `[${text}](${rewritten})`
      }
    )

    outLines.push(updated)
  }

  return outLines.join('\n')
}

function ingestMlEngineering(copiedAssets, missingAssets) {
  if (!fs.existsSync(ML_ENG_ROOT)) {
    throw new Error(`ml-engineering directory not found at ${ML_ENG_ROOT}`)
  }

  const chaptersListPath = path.join(ML_ENG_ROOT, 'chapters-md.txt')
  const chapterPaths = fs
    .readFileSync(chaptersListPath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)

  const pathToSlug = new Map()
  const slugSet = new Set()

  const initialItems = chapterPaths.map((relPath) => {
    const diskPath = path.join(ML_ENG_ROOT, relPath)
    if (!fs.existsSync(diskPath)) {
      throw new Error(`Missing chapter referenced in chapters-md.txt: ${relPath}`)
    }
    const slug = makeMlEngSlug(relPath)
    if (slugSet.has(slug)) {
      throw new Error(`Duplicate slug generated: ${slug} for ${relPath}`)
    }
    slugSet.add(slug)

    const norm = path.posix.normalize(relPath)
    pathToSlug.set(norm, slug)
    if (norm === 'README.md') {
      pathToSlug.set('.', slug)
      pathToSlug.set('', slug)
    } else if (norm.endsWith('/README.md')) {
      pathToSlug.set(path.posix.dirname(norm), slug)
    }
    return { relPath: norm, slug, diskPath }
  })

  const trackOrderMap = new Map(TRACK_DEFINITIONS.map((t) => [t.id, t.order]))
  const repoBaseUrl = 'https://github.com/stas00/ml-engineering'

  const rawLessons = initialItems.map((item, sourceIndex) => {
    const rawMarkdown = fs.readFileSync(item.diskPath, 'utf8')
    const title = extractTitle(rawMarkdown, item.relPath)
    const trackId = assignMlEngTrack(item.relPath)
    const difficulty = assignMlEngDifficulty(item.relPath, trackId)
    const excerpt = extractExcerpt(
      rawMarkdown,
      'Technical reference chapter from the Machine Learning Engineering Open Book.'
    )
    const bodyWithoutTopH1 = stripLeadingH1(rawMarkdown)
    const transformedMarkdown = transformMarkdown({
      markdown: bodyWithoutTopH1,
      contentRoot: ML_ENG_ROOT,
      repoBaseUrl,
      relFilePath: item.relPath,
      pathToSlug,
      githubBlobPrefix: null,
      copiedAssets,
      missingAssets,
    })
    const headings = extractHeadings(transformedMarkdown)
    const wordCount = countWords(rawMarkdown)
    const readingMinutes = Math.max(2, Math.round(wordCount / 220))

    return {
      slug: item.slug,
      title,
      courseId: 'ml-engineering',
      trackId,
      relFilePath: item.relPath,
      contentRoot: ML_ENG_ROOT,
      repoBaseUrl,
      githubBlobPrefix: null,
      pathToSlug,
      sourcePath: `ml-engineering/${item.relPath}`,
      sourceUrl: `${repoBaseUrl}/blob/master/${item.relPath}`,
      sourceIndex,
      excerpt,
      difficulty,
      wordCount,
      readingMinutes,
      headings,
      markdown: transformedMarkdown,
    }
  })

  rawLessons.sort((a, b) => {
    const trackDiff = (trackOrderMap.get(a.trackId) ?? 99) - (trackOrderMap.get(b.trackId) ?? 99)
    if (trackDiff !== 0) return trackDiff
    return a.sourceIndex - b.sourceIndex
  })

  return rawLessons
}

function ingestAndrewNgNotes(copiedAssets, missingAssets) {
  if (!fs.existsSync(ANDREW_NG_ROOT)) {
    console.warn('[content] Andrew-NG-Notes directory not found, skipping.')
    return []
  }

  const pathToSlug = new Map()
  for (const ch of ANDREW_NG_CHAPTERS) {
    pathToSlug.set(ch.relPath, ch.slug)
  }

  const repoBaseUrl = 'https://github.com/ashishpatel26/Andrew-NG-Notes'
  const githubBlobPrefix = `${repoBaseUrl}/blob/master/`

  return ANDREW_NG_CHAPTERS.map((ch, idx) => {
    const diskPath = path.join(ANDREW_NG_ROOT, ch.relPath)
    if (!fs.existsSync(diskPath)) {
      throw new Error(`Missing Andrew-NG-Notes file: ${ch.relPath}`)
    }
    const rawMarkdown = fs.readFileSync(diskPath, 'utf8')
    const title = ch.titleOverride || extractTitle(rawMarkdown, ch.relPath)
    const excerpt = extractExcerpt(
      rawMarkdown,
      'Comprehensive lecture notes from Andrew Ng’s Deep Learning Specialization.'
    )
    const bodyWithoutTopH1 = stripLeadingH1(rawMarkdown)
    const transformedMarkdown = transformMarkdown({
      markdown: bodyWithoutTopH1,
      contentRoot: ANDREW_NG_ROOT,
      repoBaseUrl,
      relFilePath: ch.relPath,
      pathToSlug,
      githubBlobPrefix,
      copiedAssets,
      missingAssets,
    })
    const headings = extractHeadings(transformedMarkdown)
    const wordCount = countWords(rawMarkdown)
    const readingMinutes = Math.max(3, Math.round(wordCount / 220))

    return {
      slug: ch.slug,
      title,
      courseId: 'deep-learning-andrew-ng',
      trackId: 'deep-learning',
      relFilePath: ch.relPath,
      contentRoot: ANDREW_NG_ROOT,
      repoBaseUrl,
      githubBlobPrefix,
      pathToSlug,
      sourcePath: `Andrew-NG-Notes/${ch.relPath}`,
      sourceUrl: `${repoBaseUrl}/blob/master/${ch.relPath}`,
      sourceIndex: idx,
      excerpt,
      difficulty: ch.difficulty,
      wordCount,
      readingMinutes,
      headings,
      markdown: transformedMarkdown,
    }
  })
}

function ingestCuratedCourse({
  contentRoot,
  sourceDirName,
  courseId,
  trackId,
  chapters,
  fallbackExcerpt,
  copiedAssets,
  missingAssets,
}) {
  if (!fs.existsSync(contentRoot)) {
    console.warn(`[content] ${sourceDirName} directory not found, skipping.`)
    return []
  }

  const pathToSlug = new Map()
  for (const ch of chapters) {
    pathToSlug.set(ch.relPath, ch.slug)
  }

  const repoBaseUrl = 'https://github.com/youngIcom/openforge-academy'

  return chapters.map((ch, idx) => {
    const diskPath = path.join(contentRoot, ch.relPath)
    if (!fs.existsSync(diskPath)) {
      throw new Error(`Missing ${sourceDirName} file: ${ch.relPath}`)
    }
    const rawMarkdown = fs.readFileSync(diskPath, 'utf8')
    const title = ch.titleOverride || extractTitle(rawMarkdown, ch.relPath)
    const excerpt = extractExcerpt(rawMarkdown, fallbackExcerpt)
    const bodyWithoutTopH1 = stripLeadingH1(rawMarkdown)
    const transformedMarkdown = transformMarkdown({
      markdown: bodyWithoutTopH1,
      contentRoot,
      repoBaseUrl,
      relFilePath: ch.relPath,
      pathToSlug,
      githubBlobPrefix: null,
      copiedAssets,
      missingAssets,
    })
    const headings = extractHeadings(transformedMarkdown)
    const wordCount = countWords(rawMarkdown)
    const readingMinutes = Math.max(3, Math.round(wordCount / 220))

    return {
      slug: ch.slug,
      title,
      courseId,
      trackId,
      relFilePath: ch.relPath,
      contentRoot,
      repoBaseUrl,
      githubBlobPrefix: null,
      pathToSlug,
      sourcePath: `${sourceDirName}/${ch.relPath}`,
      sourceUrl: `${repoBaseUrl}/blob/main/${sourceDirName}/${ch.relPath}`,
      sourceIndex: idx,
      excerpt,
      difficulty: ch.difficulty,
      wordCount,
      readingMinutes,
      headings,
      markdown: transformedMarkdown,
    }
  })
}

function main() {
  fs.rmSync(GENERATED_DIR, { recursive: true, force: true })
  fs.rmSync(LESSONS_OUT_DIR, { recursive: true, force: true })
  fs.rmSync(ASSETS_OUT_DIR, { recursive: true, force: true })
  ensureDir(GENERATED_DIR)
  ensureDir(LESSONS_OUT_DIR)
  ensureDir(ASSETS_OUT_DIR)

  const copiedAssets = new Set()
  const missingAssets = []

  const mlEngLessons = ingestMlEngineering(copiedAssets, missingAssets)
  const andrewNgLessons = ingestAndrewNgNotes(copiedAssets, missingAssets)
  const dlHandbookLessons = ingestCuratedCourse({
    contentRoot: DL_HANDBOOK_ROOT,
    sourceDirName: 'practical-deep-learning',
    courseId: 'practical-deep-learning',
    trackId: 'dl-handbook',
    chapters: DL_HANDBOOK_CHAPTERS,
    fallbackExcerpt: 'Practical deep learning foundations, models, frameworks, vision, NLP, and tuning.',
    copiedAssets,
    missingAssets,
  })
  const cvDetectionLessons = ingestCuratedCourse({
    contentRoot: CV_DETECTION_ROOT,
    sourceDirName: 'cv-object-detection',
    courseId: 'cv-object-detection',
    trackId: 'cv-detection-eval',
    chapters: CV_DETECTION_CHAPTERS,
    fallbackExcerpt: 'Object detection evaluation metrics, benchmarking, diagnosis, and real-world mini cases.',
    copiedAssets,
    missingAssets,
  })

  const courseGroups = [andrewNgLessons, mlEngLessons, dlHandbookLessons, cvDetectionLessons]
  const allLessons = []
  let globalOrder = 0
  let translatedLessonsId = 0

  for (const group of courseGroups) {
    group.forEach((lesson, idx) => {
      globalOrder += 1
      const prevSlug = idx > 0 ? group[idx - 1].slug : null
      const nextSlug = idx < group.length - 1 ? group[idx + 1].slug : null

      const lessonPayload = {
        slug: lesson.slug,
        title: lesson.title,
        courseId: lesson.courseId,
        trackId: lesson.trackId,
        sourcePath: lesson.sourcePath,
        sourceUrl: lesson.sourceUrl,
        difficulty: lesson.difficulty,
        wordCount: lesson.wordCount,
        readingMinutes: lesson.readingMinutes,
        headings: lesson.headings,
        markdown: lesson.markdown,
      }
      fs.writeFileSync(
        path.join(LESSONS_OUT_DIR, `${lesson.slug}.json`),
        JSON.stringify(lessonPayload)
      )

      // Check optional Indonesian Markdown translation at content-id/<slug>.md
      let hasIdTranslation = false
      let titleId
      let excerptId
      let headingsId
      const idMdPath = path.join(CONTENT_ID_DIR, `${lesson.slug}.md`)
      if (fs.existsSync(idMdPath)) {
        const rawIdMd = fs.readFileSync(idMdPath, 'utf8')
        titleId = extractTitle(rawIdMd, lesson.relFilePath)
        excerptId = extractExcerpt(rawIdMd, lesson.excerpt)
        const idBody = stripLeadingH1(rawIdMd)
        const transformedIdMd = transformMarkdown({
          markdown: idBody,
          contentRoot: lesson.contentRoot,
          repoBaseUrl: lesson.repoBaseUrl,
          relFilePath: lesson.relFilePath,
          pathToSlug: lesson.pathToSlug,
          githubBlobPrefix: lesson.githubBlobPrefix,
          copiedAssets,
          missingAssets,
        })
        headingsId = extractHeadings(transformedIdMd)
        const idPayload = {
          slug: lesson.slug,
          title: titleId,
          courseId: lesson.courseId,
          trackId: lesson.trackId,
          sourcePath: lesson.sourcePath,
          sourceUrl: lesson.sourceUrl,
          difficulty: lesson.difficulty,
          wordCount: countWords(rawIdMd),
          readingMinutes: Math.max(2, Math.round(countWords(rawIdMd) / 220)),
          headings: headingsId,
          markdown: transformedIdMd,
        }
        fs.writeFileSync(
          path.join(LESSONS_OUT_DIR, `${lesson.slug}.id.json`),
          JSON.stringify(idPayload)
        )
        hasIdTranslation = true
        translatedLessonsId += 1
      }

      allLessons.push({
        slug: lesson.slug,
        title: lesson.title,
        ...(titleId ? { titleId } : {}),
        courseId: lesson.courseId,
        trackId: lesson.trackId,
        order: globalOrder,
        sourcePath: lesson.sourcePath,
        sourceUrl: lesson.sourceUrl,
        excerpt: lesson.excerpt,
        ...(excerptId ? { excerptId } : {}),
        difficulty: lesson.difficulty,
        wordCount: lesson.wordCount,
        readingMinutes: lesson.readingMinutes,
        headings: lesson.headings,
        ...(headingsId ? { headingsId } : {}),
        hasIdTranslation,
        prevSlug,
        nextSlug,
      })
    })
  }

  const tracks = TRACK_DEFINITIONS.map((track) => {
    const trackLessons = allLessons.filter((l) => l.trackId === track.id)
    const totalMinutes = trackLessons.reduce((sum, l) => sum + l.readingMinutes, 0)
    return {
      ...track,
      lessonCount: trackLessons.length,
      totalMinutes,
      lessonSlugs: trackLessons.map((l) => l.slug),
    }
  }).filter((t) => t.lessonCount > 0)

  const courses = COURSE_DEFINITIONS.map((course) => {
    const courseTracks = tracks.filter((t) => t.courseId === course.id)
    const courseLessons = allLessons.filter((l) => l.courseId === course.id)
    const totalMinutes = courseLessons.reduce((sum, l) => sum + l.readingMinutes, 0)
    return {
      ...course,
      trackIds: courseTracks.map((t) => t.id),
      trackCount: courseTracks.length,
      lessonCount: courseLessons.length,
      totalMinutes,
    }
  }).filter((c) => c.lessonCount > 0)

  const curriculum = {
    generatedAt: new Date().toISOString(),
    stats: {
      totalCourses: courses.length,
      totalTracks: tracks.length,
      totalLessons: allLessons.length,
      translatedLessonsId,
      totalMinutes: allLessons.reduce((sum, l) => sum + l.readingMinutes, 0),
      totalAssets: copiedAssets.size,
    },
    courses,
    tracks,
    lessons: allLessons,
  }

  fs.writeFileSync(
    path.join(GENERATED_DIR, 'curriculum.json'),
    JSON.stringify(curriculum, null, 2)
  )

  console.log(
    `[content] Built ${courses.length} courses, ${tracks.length} tracks, ${allLessons.length} lessons (${translatedLessonsId} ID translated), ${copiedAssets.size} local assets.`
  )
  if (missingAssets.length > 0) {
    console.warn(`[content] Missing local assets (${missingAssets.length}):`, missingAssets)
  }
}

main()
