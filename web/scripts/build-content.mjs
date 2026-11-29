import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import GithubSlugger from 'github-slugger'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const WEB_ROOT = path.resolve(__dirname, '..')
const CONTENT_ROOT = path.resolve(WEB_ROOT, '..', 'ml-engineering')
const GENERATED_DIR = path.join(WEB_ROOT, 'src', 'generated')
const LESSONS_OUT_DIR = path.join(WEB_ROOT, 'public', 'content-lessons')
const ASSETS_OUT_DIR = path.join(WEB_ROOT, 'public', 'content-assets')

const TRACK_DEFINITIONS = [
  {
    id: 'foundations',
    order: 1,
    title: 'Foundations & Strategy',
    subtitle: 'Big-picture ML engineering mindset, cloud selection, and GPU upgrade economics.',
    icon: 'Compass',
    accentColor: 'amber',
  },
  {
    id: 'hardware',
    order: 2,
    title: 'Hardware & Infrastructure',
    subtitle: 'Accelerators (NVIDIA/AMD), CPUs, memory hierarchy, storage I/O, and high-speed networking.',
    icon: 'Cpu',
    accentColor: 'sky',
  },
  {
    id: 'orchestration',
    order: 3,
    title: 'Cluster Orchestration',
    subtitle: 'SLURM administration, job launchers, cluster performance, and Kubernetes workflows.',
    icon: 'Server',
    accentColor: 'indigo',
  },
  {
    id: 'training',
    order: 4,
    title: 'Model Training',
    subtitle: 'Parallelism, dtypes, hyperparameters, fault tolerance, instabilities, and checkpoints.',
    icon: 'Flame',
    accentColor: 'emerald',
  },
  {
    id: 'inference',
    order: 5,
    title: 'Model Inference',
    subtitle: 'KV cache sizing, throughput vs. latency tradeoffs, and serving architectures.',
    icon: 'Zap',
    accentColor: 'yellow',
  },
  {
    id: 'development',
    order: 6,
    title: 'Debugging & Testing',
    subtitle: 'PyTorch & NCCL troubleshooting, tiny synthetic models, and test automation.',
    icon: 'Bug',
    accentColor: 'rose',
  },
  {
    id: 'resources',
    order: 7,
    title: 'Resources & Appendices',
    subtitle: 'Chronicles, lessons learned, contributors, and ebook build tooling.',
    icon: 'BookOpen',
    accentColor: 'violet',
  },
]

const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.svg', '.gif', '.webp'])

function assignTrack(relPath) {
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

function assignDifficulty(relPath, trackId) {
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

function makeSlug(relPath) {
  if (relPath === 'README.md') return 'overview'
  let cleaned = relPath
    .replace(/\/README\.md$/i, '')
    .replace(/\.md$/i, '')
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

function extractExcerpt(markdown) {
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
      line.startsWith('>')
    ) {
      if (para.length > 0) break
      continue
    }

    para.push(line)
  }

  const clean = stripInlineMarkdown(para.join(' '))
  if (!clean) return 'Technical reference chapter from the Machine Learning Engineering Open Book.'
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
  const tokens = plain.trim().split(/\s+/).filter(Boolean)
  return tokens.length
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true })
}

function copyLocalImage(relFilePath, rawSrc, copiedAssets, missingAssets) {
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

  const srcDiskPath = path.join(CONTENT_ROOT, resolved)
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

function resolveNonImageLink(relFilePath, rawHref, pathToSlug) {
  const trimmed = rawHref.trim()
  if (
    !trimmed ||
    trimmed.startsWith('http://') ||
    trimmed.startsWith('https://') ||
    trimmed.startsWith('mailto:') ||
    trimmed.startsWith('#')
  ) {
    return rawHref
  }

  const hashIdx = trimmed.indexOf('#')
  const pathPart = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed
  const anchor = hashIdx >= 0 ? trimmed.slice(hashIdx + 1) : ''

  if (!pathPart) return rawHref

  const dir = path.posix.dirname(relFilePath)
  let resolved = path.posix.normalize(dir === '.' ? pathPart : path.posix.join(dir, pathPart))
  resolved = resolved.replace(/\/$/, '')

  const candidates = [
    resolved,
    `${resolved}.md`,
    `${resolved}/README.md`,
  ]

  for (const candidate of candidates) {
    if (pathToSlug.has(candidate)) {
      const targetSlug = pathToSlug.get(candidate)
      return `/lesson/${targetSlug}${anchor ? `#${anchor}` : ''}`
    }
  }

  const diskCandidate = path.join(CONTENT_ROOT, resolved)
  const isDir = fs.existsSync(diskCandidate) && fs.statSync(diskCandidate).isDirectory()
  const ghMode = isDir ? 'tree' : 'blob'
  return `https://github.com/stas00/ml-engineering/${ghMode}/master/${resolved}${anchor ? `#${anchor}` : ''}`
}

function transformMarkdown(markdown, relFilePath, pathToSlug, copiedAssets, missingAssets) {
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

    // Rewrite HTML <img ... src="...">
    let updated = line.replace(
      /(<img\b[^>]*?\bsrc=["'])([^"']+)(["'][^>]*>)/gi,
      (full, prefix, src, suffix) => {
        const rewritten = copyLocalImage(relFilePath, src, copiedAssets, missingAssets)
        return rewritten ? `${prefix}${rewritten}${suffix}` : full
      }
    )

    // Rewrite Markdown images ![alt](target)
    updated = updated.replace(
      /!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g,
      (full, alt, src, title) => {
        const rewritten = copyLocalImage(relFilePath, src, copiedAssets, missingAssets)
        if (!rewritten) return full
        return title ? `![${alt}](${rewritten} "${title}")` : `![${alt}](${rewritten})`
      }
    )

    // Rewrite non-image Markdown links [text](href)
    updated = updated.replace(
      /(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g,
      (full, text, href, title) => {
        const rewritten = resolveNonImageLink(relFilePath, href, pathToSlug)
        if (rewritten === href) return full
        return title ? `[${text}](${rewritten} "${title}")` : `[${text}](${rewritten})`
      }
    )

    outLines.push(updated)
  }

  return outLines.join('\n')
}

function main() {
  if (!fs.existsSync(CONTENT_ROOT)) {
    throw new Error(`ml-engineering directory not found at ${CONTENT_ROOT}`)
  }

  const chaptersListPath = path.join(CONTENT_ROOT, 'chapters-md.txt')
  const chapterPaths = fs
    .readFileSync(chaptersListPath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)

  // Clean output directories for deterministic builds
  fs.rmSync(GENERATED_DIR, { recursive: true, force: true })
  fs.rmSync(LESSONS_OUT_DIR, { recursive: true, force: true })
  fs.rmSync(ASSETS_OUT_DIR, { recursive: true, force: true })
  ensureDir(GENERATED_DIR)
  ensureDir(LESSONS_OUT_DIR)
  ensureDir(ASSETS_OUT_DIR)

  const pathToSlug = new Map()
  const slugSet = new Set()

  const initialItems = chapterPaths.map((relPath) => {
    const diskPath = path.join(CONTENT_ROOT, relPath)
    if (!fs.existsSync(diskPath)) {
      throw new Error(`Missing chapter referenced in chapters-md.txt: ${relPath}`)
    }
    const slug = makeSlug(relPath)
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

  const copiedAssets = new Set()
  const missingAssets = []
  const trackOrderMap = new Map(TRACK_DEFINITIONS.map((t) => [t.id, t.order]))

  const rawLessons = initialItems.map((item, sourceIndex) => {
    const rawMarkdown = fs.readFileSync(item.diskPath, 'utf8')
    const title = extractTitle(rawMarkdown, item.relPath)
    const trackId = assignTrack(item.relPath)
    const difficulty = assignDifficulty(item.relPath, trackId)
    const excerpt = extractExcerpt(rawMarkdown)
    const bodyWithoutTopH1 = stripLeadingH1(rawMarkdown)
    const transformedMarkdown = transformMarkdown(
      bodyWithoutTopH1,
      item.relPath,
      pathToSlug,
      copiedAssets,
      missingAssets
    )
    const headings = extractHeadings(transformedMarkdown)
    const wordCount = countWords(rawMarkdown)
    const readingMinutes = Math.max(2, Math.round(wordCount / 220))

    return {
      slug: item.slug,
      title,
      trackId,
      sourcePath: item.relPath,
      sourceIndex,
      excerpt,
      difficulty,
      wordCount,
      readingMinutes,
      headings,
      markdown: transformedMarkdown,
    }
  })

  // Group and order lessons by track order, preserving chapters-md.txt order within each track
  rawLessons.sort((a, b) => {
    const trackDiff = (trackOrderMap.get(a.trackId) ?? 99) - (trackOrderMap.get(b.trackId) ?? 99)
    if (trackDiff !== 0) return trackDiff
    return a.sourceIndex - b.sourceIndex
  })

  const lessons = rawLessons.map((lesson, idx) => {
    const prevSlug = idx > 0 ? rawLessons[idx - 1].slug : null
    const nextSlug = idx < rawLessons.length - 1 ? rawLessons[idx + 1].slug : null

    const lessonPayload = {
      slug: lesson.slug,
      title: lesson.title,
      trackId: lesson.trackId,
      sourcePath: lesson.sourcePath,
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

    return {
      slug: lesson.slug,
      title: lesson.title,
      trackId: lesson.trackId,
      order: idx + 1,
      sourcePath: lesson.sourcePath,
      excerpt: lesson.excerpt,
      difficulty: lesson.difficulty,
      wordCount: lesson.wordCount,
      readingMinutes: lesson.readingMinutes,
      headings: lesson.headings,
      prevSlug,
      nextSlug,
    }
  })

  const tracks = TRACK_DEFINITIONS.map((track) => {
    const trackLessons = lessons.filter((l) => l.trackId === track.id)
    const totalMinutes = trackLessons.reduce((sum, l) => sum + l.readingMinutes, 0)
    return {
      ...track,
      lessonCount: trackLessons.length,
      totalMinutes,
      lessonSlugs: trackLessons.map((l) => l.slug),
    }
  })

  const curriculum = {
    generatedAt: new Date().toISOString(),
    stats: {
      totalTracks: tracks.length,
      totalLessons: lessons.length,
      totalMinutes: lessons.reduce((sum, l) => sum + l.readingMinutes, 0),
      totalAssets: copiedAssets.size,
    },
    tracks,
    lessons,
  }

  fs.writeFileSync(
    path.join(GENERATED_DIR, 'curriculum.json'),
    JSON.stringify(curriculum, null, 2)
  )

  console.log(
    `[content] Built ${tracks.length} tracks, ${lessons.length} lessons, ${copiedAssets.size} local assets.`
  )
  if (missingAssets.length > 0) {
    console.warn(`[content] Missing local assets (${missingAssets.length}):`, missingAssets)
  }
}

main()
