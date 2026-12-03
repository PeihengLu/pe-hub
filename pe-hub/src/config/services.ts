export type ServiceId = 'pe-db' | 'pe-ensemble'

export interface ServiceDefinition {
  id: ServiceId
  name: string
  shortName: string
  description: string
  defaultPort: number
  docsPath: string
  healthPath: string
  startupCommands: string[]
}

/** Vite dev proxy paths (see vite.config.js). Avoids hitting the wrong backend port. */
function devProxyBase(id: ServiceId): string | null {
  if (!import.meta.env.DEV) return null
  return id === 'pe-db' ? '/proxy/pe-db' : '/proxy/ensemble'
}

export const PE_DB_URL =
  devProxyBase('pe-db') ??
  import.meta.env.VITE_PE_DB_URL?.trim() ??
  'http://localhost:8000'

export const ENSEMBLE_API_URL =
  devProxyBase('pe-ensemble') ??
  import.meta.env.VITE_ENSEMBLE_API_URL?.trim() ??
  'http://localhost:8001'

let runtimeUrls: Partial<Record<ServiceId, string>> = {}

/** Override backend URLs at runtime (used by the Tauri desktop shell). */
export function setRuntimeServiceUrls(urls: {
  peDbUrl?: string
  ensembleApiUrl?: string
}): void {
  runtimeUrls = {
    ...(urls.peDbUrl ? { 'pe-db': urls.peDbUrl } : {}),
    ...(urls.ensembleApiUrl ? { 'pe-ensemble': urls.ensembleApiUrl } : {}),
  }
}

export const SERVICES: Record<ServiceId, ServiceDefinition> = {
  'pe-db': {
    id: 'pe-db',
    name: 'PE Database',
    shortName: 'Database',
    description: 'Prime editing efficiency catalog and data APIs',
    defaultPort: 8000,
    docsPath: '/docs',
    healthPath: '/health',
    startupCommands: [
      './scripts/start-all.sh',
      'cd services/pe-db && uvicorn pe_db.main:app --reload --host 0.0.0.0 --port 8000',
    ],
  },
  'pe-ensemble': {
    id: 'pe-ensemble',
    name: 'PE Ensemble',
    shortName: 'Ensemble',
    description: 'Model training, evaluation, and ensemble prediction APIs',
    defaultPort: 8001,
    docsPath: '/docs',
    healthPath: '/health',
    startupCommands: [
      './scripts/start-all.sh',
      'cd services/pe-ensemble',
      'PE_DB_URL=http://localhost:8000 uvicorn pe_ensemble.main:app --reload --host 0.0.0.0 --port 8001',
    ],
  },
}

export function serviceBaseUrl(id: ServiceId): string {
  return runtimeUrls[id] ?? (id === 'pe-db' ? PE_DB_URL : ENSEMBLE_API_URL)
}

export function serviceHealthUrl(id: ServiceId): string {
  const base = serviceBaseUrl(id)
  return `${base.replace(/\/$/, '')}${SERVICES[id].healthPath}`
}

export function serviceDocsUrl(id: ServiceId): string {
  const base = serviceBaseUrl(id)
  return `${base.replace(/\/$/, '')}${SERVICES[id].docsPath}`
}
