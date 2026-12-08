import { useEffect, useRef, useState } from 'react'
import { Play, Square } from 'lucide-react'
import {
  listenLocalRun,
  startLocalRun,
  stopLocalRun,
  type LocalRunEvent,
} from '@config/desktop'

function defaultDesktopExperimentsDir(): string {
  const platform = typeof navigator === 'undefined' ? '' : navigator.platform
  if (/Mac/i.test(platform)) return '~/Library/Application Support/pe-hub/experiments'
  if (/Win/i.test(platform)) return '%LOCALAPPDATA%\\pe-hub\\experiments'
  return '~/.local/share/pe-hub/experiments'
}

interface LocalRunPanelProps {
  isDesktop: boolean
  envReady: boolean
  runMode: 'local' | 'cluster'
  experimentsDir: string
  slug: string
  scriptsRoot: string | null
  /** Benchmark runs need the bundled experiment scripts. Pipeline runs only need peen. */
  needsScripts: boolean
  canStart: boolean
  getScript: () => string
  onFinished?: () => void
}

export default function LocalRunPanel({
  isDesktop,
  envReady,
  runMode,
  experimentsDir,
  slug,
  scriptsRoot,
  needsScripts,
  canStart,
  getScript,
  onFinished,
}: LocalRunPanelProps) {
  const [runId, setRunId] = useState<string | null>(null)
  const [outputDir, setOutputDir] = useState('')
  const [lines, setLines] = useState<string[]>([])
  const [status, setStatus] = useState<'idle' | 'running' | 'ok' | 'failed'>('idle')
  const [message, setMessage] = useState<string | null>(null)
  const runIdRef = useRef<string | null>(null)
  const onFinishedRef = useRef(onFinished)
  onFinishedRef.current = onFinished

  const folder = `${experimentsDir.replace(/\/+$/, '')}/${slug}`

  useEffect(() => {
    if (!isDesktop) return undefined
    let unsubscribe = () => {}
    let cancelled = false
    void listenLocalRun((event: LocalRunEvent) => {
      if (cancelled || !runIdRef.current || event.id !== runIdRef.current) return
      if (event.kind === 'log' && event.line) {
        setLines((prev) => [...prev, event.line as string].slice(-200))
      }
      if (event.kind === 'exit') {
        const code = event.code ?? 1
        setStatus(code === 0 ? 'ok' : 'failed')
        setMessage(
          code === 0
            ? `Finished. Results are in ${folder}.`
            : `The run stopped with exit code ${code}. The log and any partial results are in ${folder}.`
        )
        onFinishedRef.current?.()
      }
    }).then((stop) => {
      if (cancelled) stop()
      else unsubscribe = stop
    })
    return () => {
      cancelled = true
      unsubscribe()
    }
  }, [isDesktop, folder])

  const start = async () => {
    const script = getScript()
    if (!script.trim()) {
      setStatus('failed')
      setMessage('Fix the pipeline before starting the run.')
      return
    }
    setLines([])
    setMessage(null)
    setStatus('running')
    try {
      const started = await startLocalRun(slug, script)
      runIdRef.current = started.id
      setRunId(started.id)
      setOutputDir(started.outputDir)
      setMessage(`Running. Results are written to ${started.outputDir}.`)
    } catch (error) {
      setStatus('failed')
      setRunId(null)
      setMessage(error instanceof Error ? error.message : 'Could not start the run.')
    }
  }

  const stop = async () => {
    if (!runId) return
    try {
      await stopLocalRun(runId)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not stop the run.')
    }
  }

  const missingScripts = needsScripts && !scriptsRoot
  const canRun =
    isDesktop && runMode === 'local' && envReady && canStart && !missingScripts && status !== 'running'

  let guidance = ''
  if (!isDesktop) {
    const desktopDefault = defaultDesktopExperimentsDir()
    guidance = `Start a local run from the PE Hub desktop app. It uses the app Python environment and writes results to the experiments folder in Desktop settings (default ${desktopDefault}). Copy the script to run it from a repository checkout or to submit it on a cluster, and set the experiments directory above to that same folder.`
  } else if (runMode === 'cluster') {
    guidance = `Copy the script and submit it on the cluster. After the jobs finish, rsync the results into ${folder}.`
  } else if (!envReady) {
    guidance =
      'Finish desktop setup so this app can run peen. Results will be written to the experiments folder above.'
  } else if (missingScripts) {
    guidance = `This build does not include the benchmark scripts. Copy the script and run it from a PE Hub checkout. Keep the experiments directory set to ${experimentsDir} so results land where this app reads them.`
  } else {
    guidance = `Run locally uses the Python environment inside this app. Results, the script, and logs are written to ${folder}.`
  }

  return (
    <div className="space-y-3">
      <p className="text-sm text-ink-muted">{guidance}</p>
      {isDesktop && runMode === 'local' && (
        <div className="flex flex-wrap items-center gap-2">
          {status === 'running' ? (
            <button
              type="button"
              onClick={() => void stop()}
              className="inline-flex items-center gap-2 rounded-lg border border-line bg-surface px-3 py-2 text-sm font-semibold text-ink hover:bg-surface-raised"
            >
              <Square className="w-4 h-4" />
              Stop run
            </button>
          ) : (
            <button
              type="button"
              disabled={!canRun}
              onClick={() => void start()}
              className="inline-flex items-center gap-2 rounded-lg bg-primary-600 px-3 py-2 text-sm font-semibold text-header hover:bg-primary-700 disabled:bg-surface-raised disabled:text-ink-faint"
            >
              <Play className="w-4 h-4" />
              Run locally
            </button>
          )}
          {(outputDir || status !== 'idle') && (
            <span className="font-mono text-xs text-ink-muted break-all">
              {outputDir || folder}
            </span>
          )}
        </div>
      )}
      {message && (
        <p
          className={`text-sm ${
            status === 'failed' ? 'text-red-800' : status === 'ok' ? 'text-emerald-800' : 'text-ink'
          }`}
        >
          {message}
        </p>
      )}
      {lines.length > 0 && (
        <pre className="max-h-52 w-full min-w-0 overflow-auto whitespace-pre-wrap break-all rounded-md border border-line bg-surface p-3 font-mono text-xs text-ink">
          {lines.join('\n')}
        </pre>
      )}
    </div>
  )
}
