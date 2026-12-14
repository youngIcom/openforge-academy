import {
  BookOpen,
  Brain,
  Bug,
  Compass,
  Cpu,
  Flame,
  Layers,
  ScanSearch,
  Server,
  Zap,
  type LucideIcon,
} from 'lucide-react'
import type { Difficulty } from '../types/curriculum'

export const TRACK_ICONS: Record<string, LucideIcon> = {
  Brain,
  Compass,
  Cpu,
  Server,
  Flame,
  Zap,
  Bug,
  BookOpen,
  Layers,
  ScanSearch,
  DeepLearning: Brain,
  MLEngineering: Flame,
}

const CYAN_ACCENT = {
  badge: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
  bar: 'bg-cyan-400',
  border: 'hover:border-cyan-400/50',
  text: 'text-cyan-300',
}

const EMERALD_ACCENT = {
  badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  bar: 'bg-emerald-400',
  border: 'hover:border-emerald-400/50',
  text: 'text-emerald-300',
}

export const TRACK_ACCENTS: Record<
  string,
  { badge: string; bar: string; border: string; text: string }
> = {
  cyan: CYAN_ACCENT,
  amber: {
    badge: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    bar: 'bg-amber-400',
    border: 'hover:border-amber-400/50',
    text: 'text-amber-300',
  },
  sky: {
    badge: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
    bar: 'bg-sky-400',
    border: 'hover:border-sky-400/50',
    text: 'text-sky-300',
  },
  indigo: {
    badge: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30',
    bar: 'bg-indigo-400',
    border: 'hover:border-indigo-400/50',
    text: 'text-indigo-300',
  },
  emerald: EMERALD_ACCENT,
  yellow: {
    badge: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/30',
    bar: 'bg-yellow-400',
    border: 'hover:border-yellow-400/50',
    text: 'text-yellow-300',
  },
  rose: {
    badge: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
    bar: 'bg-rose-400',
    border: 'hover:border-rose-400/50',
    text: 'text-rose-300',
  },
  violet: {
    badge: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
    bar: 'bg-violet-400',
    border: 'hover:border-violet-400/50',
    text: 'text-violet-300',
  },
  teal: {
    badge: 'bg-teal-500/15 text-teal-300 border-teal-500/30',
    bar: 'bg-teal-400',
    border: 'hover:border-teal-400/50',
    text: 'text-teal-300',
  },
  orange: {
    badge: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
    bar: 'bg-orange-400',
    border: 'hover:border-orange-400/50',
    text: 'text-orange-300',
  },
  'deep-learning': CYAN_ACCENT,
  'ml-engineering': EMERALD_ACCENT,
}

export const DIFFICULTY_STYLES: Record<Difficulty, string> = {
  Beginner: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  Intermediate: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  Advanced: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
}
