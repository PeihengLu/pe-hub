import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import {
  CheckCircle2,
  Dna,
  Download,
  FolderOpen,
  Loader2,
  RefreshCw,
  Settings,
  Terminal,
  X,
} from 'lucide-react'
import {
  DESKTOP_ASSETS,
  downloadDesktopAssets,
  getDesktopStatus,
  installCliTools,
  isTauriDesktop,
  listenBootstrapLogs,
  openAppDataDir,
  runDesktopBootstrap,
  startDesktopBackends,
  uninstallCliTools,
  type DesktopAssetId,
  type DesktopStatus,
} from '@config/desktop'
import { setRuntimeServiceUrls } from '@config/services'

type Phase = 'checking' | 'setup' | 'bootstrapping' | 'starting' | 'ready' | 'error'

export default function DesktopSetupGate({ children }: { children: ReactNode }) {
  const isDesktop = isTauriDesktop()
  const [phase, setPhase] = useState<Phase>(isDesktop ? 'checking' : 'ready')
  const [status, setStatus] = useState<DesktopStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [installCli, setInstallCli] = useState(true)
  const [installOptiprime, setInstallOptiprime] = useState(true)
  const [selectedAssets, setSelectedAssets] = useState<DesktopAssetId[]>(() =>
    DESKTOP_ASSETS.filter((a) => a.defaultSelected).map((a) => a.id)
  )
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [cliBusy, setCliBusy] = useState(false)
  const [downloadingAsset, setDownloadingAsset] = useState<DesktopAssetId | null>(null)
  const [assetLogs, setAssetLogs] = useState<string[]>([])
  const [assetError, setAssetError] = useState<string | null>(null)
  const logEndRef = useRef<HTMLDivElement | null>(null)

  const toggleAsset = (id: DesktopAssetId) => {
    setSelectedAssets((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    )
  }

  const launchBackends = useCallback(async () => {
    setPhase('starting')
    setError(null)
    try {
      const urls = await startDesktopBackends()
      setRuntimeServiceUrls(urls)
      const next = await getDesktopStatus()
      setStatus(next)
      setPhase('ready')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setPhase('error')
    }
  }, [])

  const initialize = useCallback(async () => {
    setPhase('checking')
    setError(null)
    try {
      const next = await getDesktopStatus()
      setStatus(next)
      setInstallOptiprime(next.platform !== 'windows')
      if (!next.envReady) {
        setPhase('setup')
        return
      }
      await launchBackends()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setPhase('error')
    }
  }, [launchBackends])

  useEffect(() => {
    if (!isDesktop) return
    void initialize()
  }, [isDesktop, initialize])

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [logs])

  const handleRunSetup = async () => {
    setPhase('bootstrapping')
    setError(null)
    setLogs(['Starting PE Hub Python 3.11 environment setup...'])
    const unlisten = await listenBootstrapLogs((line) => {
      setLogs((prev) => [...prev.slice(-400), line])
    })
    try {
      const updated = await runDesktopBootstrap({
        installOptiprime,
        installCli,
        downloadAssets: selectedAssets,
      })
      setStatus(updated)
      await launchBackends()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setPhase('error')
    } finally {
      unlisten()
    }
  }

  const handleToggleCli = async () => {
    if (!status) return
    setCliBusy(true)
    try {
      const cli = status.cli.installed
        ? await uninstallCliTools()
        : await installCliTools()
      setStatus({ ...status, cli })
    } catch (err) {
      setAssetError(err instanceof Error ? err.message : String(err))
    } finally {
      setCliBusy(false)
    }
  }

  const handleDownloadAsset = async (assetId: DesktopAssetId) => {
    setDownloadingAsset(assetId)
    setAssetError(null)
    setAssetLogs([`Starting download for ${assetId}...`])
    const unlisten = await listenBootstrapLogs((line) => {
      setAssetLogs((prev) => [...prev.slice(-100), line])
    })
    try {
      const updated = await downloadDesktopAssets([assetId])
      setStatus(updated)
    } catch (err) {
      setAssetError(err instanceof Error ? err.message : String(err))
    } finally {
      unlisten()
      setDownloadingAsset(null)
    }
  }

  if (!isDesktop) {
    return <>{children}</>
  }

  if (phase === 'ready') {
    return (
      <>
        {children}
        <button
          type="button"
          onClick={() => setSettingsOpen(true)}
          className="fixed bottom-4 right-4 z-40 inline-flex items-center gap-1.5 rounded-full bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-white shadow-lg hover:bg-slate-800"
          title="Desktop, Data & CLI settings"
        >
          <Settings className="h-3.5 w-3.5" />
          Desktop
        </button>

        {settingsOpen && status && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
            <div className="w-full max-w-xl max-h-[90vh] overflow-y-auto rounded-xl bg-white p-6 shadow-2xl space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Dna className="h-5 w-5 text-indigo-600" />
                  <h2 className="text-base font-semibold text-slate-900">
                    PE Hub Desktop ({status.appVersion})
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(false)}
                  className="rounded p-1 text-slate-500 hover:bg-slate-100"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700 space-y-1">
                <div>
                  <span className="font-medium">App data:</span>{' '}
                  <code className="break-all">{status.appDataDir}</code>
                </div>
                <div>
                  <span className="font-medium">ViennaRNA:</span>{' '}
                  {status.hasViennarna ? 'Installed' : 'Not installed (optional on Windows)'}
                </div>
                <div>
                  <span className="font-medium">OptiPrime (JAX/RS3):</span>{' '}
                  {status.hasOptiprime ? 'Installed' : 'Not installed'}
                </div>
              </div>

              <div className="rounded-lg border border-slate-200 p-4 space-y-2">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <Terminal className="h-4 w-4 text-slate-700" />
                    <div>
                      <div className="text-sm font-medium text-slate-900">
                        Command-line tools (<code>pedb</code>, <code>peen</code>)
                      </div>
                      <div className="text-xs text-slate-500">
                        {status.cli.installed
                          ? `Installed in ${status.cli.binDir}`
                          : 'Install shims into your user PATH without needing Conda'}
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={cliBusy}
                    onClick={() => void handleToggleCli()}
                    className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
                  >
                    {cliBusy
                      ? 'Working...'
                      : status.cli.installed
                        ? 'Uninstall CLI'
                        : 'Install CLI'}
                  </button>
                </div>
                {status.cli.note && (
                  <p className="text-xs text-emerald-700">{status.cli.note}</p>
                )}
              </div>

              <div className="rounded-lg border border-slate-200 p-4 space-y-3">
                <div className="flex items-center gap-2 text-sm font-medium text-slate-900">
                  <Download className="h-4 w-4 text-slate-700" />
                  Datasets &amp; Model Weights
                </div>
                <div className="space-y-2">
                  {DESKTOP_ASSETS.map((asset) => {
                    const installed = status.installedAssets.includes(asset.id)
                    const busy = downloadingAsset === asset.id
                    return (
                      <div
                        key={asset.id}
                        className="flex items-center justify-between gap-3 rounded-md border border-slate-100 bg-slate-50 px-3 py-2"
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-medium text-slate-900">
                            {asset.label}{' '}
                            <span className="text-slate-500 font-normal">
                              ({asset.sizeHint})
                            </span>
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {asset.description}
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={downloadingAsset !== null}
                          onClick={() => void handleDownloadAsset(asset.id)}
                          className="shrink-0 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {busy
                            ? 'Downloading...'
                            : installed
                              ? 'Re-download'
                              : 'Download'}
                        </button>
                      </div>
                    )
                  })}
                </div>
                {assetError && (
                  <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2">
                    {assetError}
                  </p>
                )}
                {assetLogs.length > 0 && (
                  <div className="h-28 overflow-y-auto rounded bg-slate-950 p-2 font-mono text-[10px] text-slate-200">
                    {assetLogs.map((line, i) => (
                      <div key={i} className="whitespace-pre-wrap break-all">
                        {line}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => void openAppDataDir()}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                  Open Data Folder
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSettingsOpen(false)
                    setPhase('setup')
                  }}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Re-run Python Setup
                </button>
              </div>
            </div>
          </div>
        )}
      </>
    )
  }

  return (
    <div className="min-h-screen bg-slate-50 flex items-center justify-center p-6">
      <div className="w-full max-w-xl rounded-2xl bg-white border border-slate-200 shadow-lg p-6 space-y-5">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-indigo-600 p-2.5 text-white">
            <Dna className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-slate-900">PE Hub Desktop</h1>
            <p className="text-xs text-slate-500">
              Prime Editing Database &amp; Model Ensemble
            </p>
          </div>
        </div>

        {(phase === 'checking' || phase === 'starting') && (
          <div className="flex items-center gap-3 rounded-lg bg-slate-50 p-4 text-sm text-slate-700">
            <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
            <span>
              {phase === 'checking'
                ? 'Checking local Python environment...'
                : 'Starting PE Database and PE Ensemble services...'}
            </span>
          </div>
        )}

        {phase === 'setup' && (
          <div className="space-y-4">
            <p className="text-sm text-slate-700">
              First-time setup will create an isolated Python 3.11 environment inside your
              application data folder using the bundled <code>micromamba</code> runtime and
              download the selected data &amp; model bundles.
            </p>

            <div className="space-y-2.5 rounded-lg border border-slate-200 p-4">
              <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Runtime &amp; CLI
              </div>
              <label className="flex items-start gap-2.5 text-sm text-slate-800 cursor-pointer">
                <input
                  type="checkbox"
                  className="mt-1"
                  checked={installCli}
                  onChange={(e) => setInstallCli(e.target.checked)}
                />
                <span>
                  <span className="font-medium">
                    Install <code>pedb</code> and <code>peen</code> CLI tools
                  </span>
                  <span className="block text-xs text-slate-500">
                    Adds command-line shims to your user PATH so you can run PE Hub from any
                    terminal without Conda.
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-2.5 text-sm text-slate-800 cursor-pointer">
                <input
                  type="checkbox"
                  className="mt-1"
                  checked={installOptiprime}
                  onChange={(e) => setInstallOptiprime(e.target.checked)}
                />
                <span>
                  <span className="font-medium">Install OptiPrime (JAX / Flax / RS3)</span>
                  <span className="block text-xs text-slate-500">
                    {status?.platform === 'windows'
                      ? 'Optional on Windows (best-effort; DeepPrime, OPED, and PRIDICT2 are always installed).'
                      : 'Adds OptiPrime mechanistic model support alongside DeepPrime, OPED, and PRIDICT2.'}
                  </span>
                </span>
              </label>
            </div>

            <div className="space-y-2.5 rounded-lg border border-slate-200 p-4">
              <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Data &amp; Model Weights (Optional, can also download later)
              </div>
              {DESKTOP_ASSETS.map((asset) => (
                <label
                  key={asset.id}
                  className="flex items-start gap-2.5 text-sm text-slate-800 cursor-pointer"
                >
                  <input
                    type="checkbox"
                    className="mt-1"
                    checked={selectedAssets.includes(asset.id)}
                    onChange={() => toggleAsset(asset.id)}
                  />
                  <span>
                    <span className="font-medium">
                      {asset.label}{' '}
                      <span className="text-xs font-normal text-slate-500">
                        ({asset.sizeHint})
                      </span>
                    </span>
                    <span className="block text-xs text-slate-500">
                      {asset.description}
                    </span>
                  </span>
                </label>
              ))}
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => void handleRunSetup()}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
              >
                <CheckCircle2 className="h-4 w-4" />
                Initialize Environment &amp; Download Data
              </button>
            </div>
          </div>
        )}

        {phase === 'bootstrapping' && (
          <div className="space-y-3">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-800">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
              Setting up Python 3.11, packages, and selected data bundles...
            </div>
            <div className="h-56 overflow-y-auto rounded-lg bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-200">
              {logs.map((line, idx) => (
                <div key={idx} className="whitespace-pre-wrap break-all">
                  {line}
                </div>
              ))}
              <div ref={logEndRef} />
            </div>
          </div>
        )}

        {phase === 'error' && (
          <div className="space-y-3">
            <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
              {error ?? 'An unexpected error occurred.'}
            </div>
            {logs.length > 0 && (
              <div className="h-40 overflow-y-auto rounded-lg bg-slate-950 p-3 font-mono text-[11px] text-slate-200">
                {logs.slice(-60).map((line, idx) => (
                  <div key={idx} className="whitespace-pre-wrap break-all">
                    {line}
                  </div>
                ))}
              </div>
            )}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setPhase('setup')}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
              >
                Back to Setup
              </button>
              <button
                type="button"
                onClick={() => void initialize()}
                className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-700"
              >
                Retry
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
