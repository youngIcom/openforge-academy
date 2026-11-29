export type PyodideRuntimeStatus = 'idle' | 'loading' | 'running'

export interface LabTestResult {
  name: string
  passed: boolean
  error?: string
}

export interface PythonRunResult {
  stdout: string
  stderr: string
  error: string | null
  testResults: LabTestResult[]
}

interface PendingRun {
  resolve: (result: PythonRunResult) => void
  onStatus?: (status: PyodideRuntimeStatus) => void
  timer: ReturnType<typeof setTimeout>
}

let worker: Worker | null = null
let seq = 0
const pending = new Map<number, PendingRun>()

function getWorker(): Worker {
  if (!worker) {
    const base = import.meta.env.BASE_URL || '/'
    const normalizedBase = base.endsWith('/') ? base : `${base}/`
    worker = new Worker(`${normalizedBase}pyodide-worker.js`)
    worker.onmessage = (event: MessageEvent) => {
      const data = event.data as {
        id: number
        type: 'status' | 'result'
        status?: PyodideRuntimeStatus
        stdout?: string
        stderr?: string
        error?: string | null
        testResults?: LabTestResult[]
      }
      const entry = pending.get(data.id)
      if (!entry) return

      if (data.type === 'status' && data.status) {
        entry.onStatus?.(data.status)
        return
      }

      if (data.type === 'result') {
        clearTimeout(entry.timer)
        pending.delete(data.id)
        entry.onStatus?.('idle')
        entry.resolve({
          stdout: data.stdout ?? '',
          stderr: data.stderr ?? '',
          error: data.error ?? null,
          testResults: data.testResults ?? [],
        })
      }
    }
    worker.onerror = (err) => {
      for (const [id, entry] of pending.entries()) {
        clearTimeout(entry.timer)
        entry.onStatus?.('idle')
        entry.resolve({
          stdout: '',
          stderr: '',
          error: `Pyodide worker failed: ${err.message || 'Unknown error'}`,
          testResults: [],
        })
        pending.delete(id)
      }
      resetWorker()
    }
  }
  return worker
}

export function resetWorker(): void {
  if (worker) {
    worker.terminate()
    worker = null
  }
}

export function runPythonInBrowser(params: {
  code: string
  testCode?: string
  packages?: string[]
  onStatus?: (status: PyodideRuntimeStatus) => void
  timeoutMs?: number
}): Promise<PythonRunResult> {
  const { code, testCode = '', packages = [], onStatus, timeoutMs = 15000 } = params
  const id = ++seq
  const w = getWorker()

  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      pending.delete(id)
      resetWorker()
      onStatus?.('idle')
      resolve({
        stdout: '',
        stderr: '',
        error: `Execution timed out after ${Math.round(timeoutMs / 1000)}s (check for infinite loops).`,
        testResults: [],
      })
    }, timeoutMs)

    pending.set(id, { resolve, onStatus, timer })
    onStatus?.('loading')
    w.postMessage({ id, type: 'run', code, testCode, packages })
  })
}
