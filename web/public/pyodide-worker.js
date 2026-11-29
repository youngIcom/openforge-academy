/* global importScripts, loadPyodide */

let pyodideInstance = null
let pyodideLoadingPromise = null

async function ensurePyodide(packages) {
  if (!pyodideInstance) {
    if (!pyodideLoadingPromise) {
      pyodideLoadingPromise = (async () => {
        importScripts('https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js')
        const py = await loadPyodide({
          indexURL: 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/',
        })
        pyodideInstance = py
        return py
      })()
    }
    await pyodideLoadingPromise
  }

  if (Array.isArray(packages) && packages.length > 0) {
    await pyodideInstance.loadPackage(packages)
  }
  return pyodideInstance
}

self.onmessage = async (event) => {
  const { id, type, code, testCode, packages } = event.data || {}
  if (type !== 'run') return

  try {
    self.postMessage({ id, type: 'status', status: 'loading' })
    const pyodide = await ensurePyodide(packages)

    self.postMessage({ id, type: 'status', status: 'running' })

    pyodide.globals.set('__user_code__', code || '')
    pyodide.globals.set('__test_code__', testCode || '')

    const rawResult = await pyodide.runPythonAsync(`
import io, json, sys, traceback

_stdout = io.StringIO()
_stderr = io.StringIO()
_old_out, _old_err = sys.stdout, sys.stderr
sys.stdout, sys.stderr = _stdout, _stderr

_ns = {"__name__": "__main__"}
_exec_error = None
_test_results = []

try:
    exec(compile(__user_code__, "<lesson_code>", "exec"), _ns)
except Exception:
    _exec_error = traceback.format_exc()

if not _exec_error and __test_code__:
    _ns["__test_results__"] = _test_results
    try:
        exec(compile(__test_code__, "<lesson_tests>", "exec"), _ns)
    except Exception:
        _test_results.append({
            "name": "Test Harness",
            "passed": False,
            "error": traceback.format_exc()
        })

sys.stdout, sys.stderr = _old_out, _old_err

json.dumps({
    "stdout": _stdout.getvalue(),
    "stderr": _stderr.getvalue(),
    "error": _exec_error,
    "testResults": _ns.get("__test_results__", _test_results)
})
`)

    const parsed = JSON.parse(rawResult)
    self.postMessage({ id, type: 'result', ...parsed })
  } catch (err) {
    self.postMessage({
      id,
      type: 'result',
      stdout: '',
      stderr: '',
      error: err instanceof Error ? err.message : String(err),
      testResults: [],
    })
  }
}
