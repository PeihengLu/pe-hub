import {
  ARC_PROTOCOL,
  type ProtocolSpec,
} from '@apps/ensemble/experiments/catalog'

export const DESIGN_STORAGE_KEY = 'pe-hub.experiment-designs.v1'

export interface SavedDesign {
  id: string
  name: string
  modelIds: string[]
  conditionIds: string[]
  protocol: ProtocolSpec
}

function isProtocol(value: unknown): value is ProtocolSpec {
  if (!value || typeof value !== 'object') return false
  const protocol = value as ProtocolSpec
  return (
    protocol.name === 'holdout_3' &&
    typeof protocol.trainPct === 'number' &&
    typeof protocol.valPct === 'number' &&
    typeof protocol.testPct === 'number' &&
    typeof protocol.baseSeed === 'number' &&
    typeof protocol.nSeeds === 'number' &&
    typeof protocol.nTrials === 'number' &&
    typeof protocol.loadPretrained === 'boolean'
  )
}

export function isSavedDesign(value: unknown): value is SavedDesign {
  if (!value || typeof value !== 'object') return false
  const design = value as SavedDesign
  return (
    typeof design.id === 'string' &&
    design.id.length > 0 &&
    typeof design.name === 'string' &&
    Array.isArray(design.modelIds) &&
    design.modelIds.every((id) => typeof id === 'string') &&
    Array.isArray(design.conditionIds) &&
    design.conditionIds.every((id) => typeof id === 'string') &&
    isProtocol(design.protocol)
  )
}

export function parseSavedDesigns(raw: string | null): SavedDesign[] {
  if (!raw) return []
  try {
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return []
    return parsed.filter(isSavedDesign)
  } catch {
    return []
  }
}

export function loadSavedDesigns(): SavedDesign[] {
  if (typeof localStorage === 'undefined') return []
  return parseSavedDesigns(localStorage.getItem(DESIGN_STORAGE_KEY))
}

export function arcProtocolCopy(): ProtocolSpec {
  return { ...ARC_PROTOCOL }
}
