export interface BackendUrls {
  peDbUrl: string
  ensembleApiUrl: string
}

export interface CliStatus {
  installed: boolean
  binDir: string
  commands: string[]
  note: string | null
}

export type DesktopAssetId = 'starter-datasets' | 'base-weights' | 'scratch-weights'

export interface DesktopAssetInfo {
  id: DesktopAssetId
  label: string
  sizeHint: string
  description: string
  defaultSelected: boolean
}

export const DESKTOP_ASSETS: DesktopAssetInfo[] = [
  {
    id: 'starter-datasets',
    label: 'Starter Catalog & Standardized Datasets',
    sizeHint: '~40 MB',
    description: 'Browsable SQLite catalog and standardized parquet edit datasets.',
    defaultSelected: true,
  },
  {
    id: 'base-weights',
    label: 'Pretrained Base Model Weights',
    sizeHint: '~200 MB',
    description: 'Vendor pretrained weights for DeepPrime, OPED, PRIDICT2, and OptiPrime.',
    defaultSelected: true,
  },
  {
    id: 'scratch-weights',
    label: 'Scratch Benchmark Weights (135 seeds)',
    sizeHint: '~1.6 GB',
    description: 'Optional holdout-3 benchmark checkpoints from experiment-weights-v1.',
    defaultSelected: false,
  },
]

export interface DesktopStatus {
  appVersion: string
  platform: string
  appDataDir: string
  dataDir: string
  weightsDir: string
  experimentsDir: string
  envReady: boolean
  hasViennarna: boolean
  hasOptiprime: boolean
  bootstrapWarnings: string[]
  installedAssets: string[]
  backendUrls: BackendUrls | null
  cli: CliStatus
}

export interface BootstrapOptions {
  installOptiprime: boolean
  installCli: boolean
  downloadAssets: DesktopAssetId[]
  dataDir?: string
  weightsDir?: string
  experimentsDir?: string
}

export interface UpdateStoragePathsOptions {
  dataDir: string
  weightsDir: string
  experimentsDir: string
  copyExisting: boolean
}

export interface SyncedBenchmarkFile {
  id: string
  name: string
  path: string
  kind: 'json' | 'csv' | string
  content: string
}

interface TauriInternals {
  invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>
  transformCallback?: (callback: (payload: unknown) => void, once?: boolean) => number
}

function getTauriInternals(): TauriInternals | null {
  if (typeof window === 'undefined') return null
  const internals = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals })
    .__TAURI_INTERNALS__
  return internals && typeof internals.invoke === 'function' ? internals : null
}

export function isTauriDesktop(): boolean {
  return getTauriInternals() !== null
}

async function invoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const internals = getTauriInternals()
  if (!internals) {
    throw new Error(`Tauri runtime unavailable for command: ${cmd}`)
  }
  return internals.invoke<T>(cmd, args)
}

export function getDesktopStatus(): Promise<DesktopStatus> {
  return invoke<DesktopStatus>('get_desktop_status')
}

export function runDesktopBootstrap(options: BootstrapOptions): Promise<DesktopStatus> {
  return invoke<DesktopStatus>('run_bootstrap', { options })
}

export function downloadDesktopAssets(assetIds: DesktopAssetId[]): Promise<DesktopStatus> {
  return invoke<DesktopStatus>('download_assets', { assetIds })
}

export function startDesktopBackends(): Promise<BackendUrls> {
  return invoke<BackendUrls>('start_backends')
}

export function installCliTools(): Promise<CliStatus> {
  return invoke<CliStatus>('install_cli_tools')
}

export function uninstallCliTools(): Promise<CliStatus> {
  return invoke<CliStatus>('uninstall_cli_tools')
}

export function openAppDataDir(): Promise<void> {
  return invoke<void>('open_app_data_dir')
}

export function openExperimentsDir(): Promise<void> {
  return invoke<void>('open_experiments_dir')
}

export function updateStoragePaths(
  options: UpdateStoragePathsOptions
): Promise<DesktopStatus> {
  return invoke<DesktopStatus>('update_storage_paths', { options })
}

export function listSyncedBenchmarks(): Promise<SyncedBenchmarkFile[]> {
  return invoke<SyncedBenchmarkFile[]>('list_synced_benchmarks')
}

export async function listenBootstrapLogs(
  onLine: (line: string) => void
): Promise<() => void> {
  const internals = getTauriInternals()
  if (!internals || typeof internals.transformCallback !== 'function') {
    return () => {}
  }

  const handlerId = internals.transformCallback((event: unknown) => {
    const payload = (event as { payload?: unknown })?.payload
    if (typeof payload === 'string') {
      onLine(payload)
    }
  })

  try {
    const eventId = await internals.invoke<number>('plugin:event|listen', {
      event: 'desktop://bootstrap-log',
      target: { kind: 'Any' },
      handler: handlerId,
    })
    return () => {
      void internals.invoke('plugin:event|unlisten', {
        event: 'desktop://bootstrap-log',
        eventId,
      })
    }
  } catch {
    return () => {}
  }
}
