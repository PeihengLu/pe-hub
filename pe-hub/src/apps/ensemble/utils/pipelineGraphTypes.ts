import type { AttributeFilterRow, SplitStrategy } from '@apps/database/config/exportAttributes'
import type { CombineMethod } from '@apps/ensemble/config/combineMethods'
import type { EnsembleKind, TunableParamOverride } from '@apps/ensemble/services/api'
import {
  DEFAULT_HYPERPARAMETERS,
  type HyperparameterFormState,
} from '@apps/ensemble/components/TrainingHyperparametersPanel'

/** Canvas block kinds. */
export type PipelineNodeKind =
  | 'model'
  | 'data'
  | 'tune'
  | 'train'
  | 'fine_tune'
  | 'ensemble'
  | 'evaluate'

/** Typed wire kinds. */
export type PipelinePortKind = 'model' | 'data' | 'weights' | 'hparams' | 'ensemble'

export interface PipelineDataState {
  filterRows: AttributeFilterRow[]
  splitStrategy: SplitStrategy
  trainPct: string
  valPct: string
  testPct: string
  cvFolds: string
  useOriginalFold: boolean
  originalFoldTestValue: string
  splitRandomState: string
}

export interface ModelNodeData {
  kind: 'model'
  label: string
  modelName: string
}

export interface DataNodeData {
  kind: 'data'
  label: string
  data: PipelineDataState
}

export interface TuneNodeData {
  kind: 'tune'
  label: string
  device: string
  nTrials: number
  registerBestWeights: boolean
  /** Model-scoped tunable parameter overrides keyed by model name. */
  modelParamOverrides?: Record<string, Record<string, TunableParamOverride>>
  /** Optimizer-scoped tunable parameter overrides keyed by optimizer name. */
  optimizerParamOverrides?: Record<string, Record<string, TunableParamOverride>>
}

export interface TrainNodeData {
  kind: 'train'
  label: string
  device: string
  optimizer?: string
  hyperparameters: HyperparameterFormState
  /** Search training hyperparameters with Optuna before registering this block's weights. */
  tuneEnabled?: boolean
  nTrials?: number
  modelParamOverrides?: Record<string, Record<string, TunableParamOverride>>
  optimizerParamOverrides?: Record<string, Record<string, TunableParamOverride>>
}

export interface FineTuneNodeData {
  kind: 'fine_tune'
  label: string
  device: string
  optimizer?: string
  hyperparameters: HyperparameterFormState
}

export interface EnsembleNodeData {
  kind: 'ensemble'
  label: string
  device: string
  ensembleKind: EnsembleKind
  combine: CombineMethod
  memberSlots: number
}

export interface EvaluateNodeData {
  kind: 'evaluate'
  label: string
  device: string
}

export type PipelineNodeData =
  | ModelNodeData
  | DataNodeData
  | TuneNodeData
  | TrainNodeData
  | FineTuneNodeData
  | EnsembleNodeData
  | EvaluateNodeData

export const PORT_COLORS: Record<PipelinePortKind, string> = {
  model: '#c9a227',
  data: '#8a756c',
  weights: '#271416',
  hparams: '#5c4a45',
  ensemble: '#5c4a45',
}

export function defaultDataState(): PipelineDataState {
  return {
    filterRows: [],
    splitStrategy: 'holdout_3',
    trainPct: '0.7',
    valPct: '0.15',
    testPct: '0.15',
    cvFolds: '5',
    useOriginalFold: false,
    originalFoldTestValue: '-1',
    splitRandomState: '42',
  }
}

export function nodeKindLabel(kind: PipelineNodeKind): string {
  switch (kind) {
    case 'fine_tune':
      return 'Fine-tune'
    case 'tune':
      return 'Tune'
    case 'data':
      return 'Data'
    case 'model':
      return 'Model'
    case 'train':
      return 'Train'
    case 'ensemble':
      return 'Ensemble'
    case 'evaluate':
      return 'Evaluate'
  }
}

/** Zero-based index for the next `Kind N` label, counting only that block type. */
export function nextBlockIndex(kind: PipelineNodeKind, existingLabels: readonly string[]): number {
  const prefix = `${nodeKindLabel(kind)} `
  const used = new Set<number>()
  for (const label of existingLabels) {
    if (!label.startsWith(prefix)) continue
    const suffix = label.slice(prefix.length)
    if (/^\d+$/.test(suffix)) used.add(Number(suffix))
  }
  let number = 1
  while (used.has(number)) number += 1
  return number - 1
}

export function createNodeData(kind: PipelineNodeKind, index: number): PipelineNodeData {
  const n = index + 1
  switch (kind) {
    case 'model':
      return { kind, label: `Model ${n}`, modelName: 'deepprime' }
    case 'data':
      return {
        kind,
        label: `Data ${n}`,
        data: defaultDataState(),
      }
    case 'tune':
      return {
        kind,
        label: `Tune ${n}`,
        device: 'auto',
        nTrials: 20,
        registerBestWeights: true,
        modelParamOverrides: {},
        optimizerParamOverrides: {},
      }
    case 'train':
      return {
        kind,
        label: `Train ${n}`,
        device: 'auto',
        optimizer: 'adam',
        hyperparameters: { ...DEFAULT_HYPERPARAMETERS },
        tuneEnabled: false,
        nTrials: 20,
        modelParamOverrides: {},
        optimizerParamOverrides: {},
      }
    case 'fine_tune':
      return {
        kind,
        label: `Fine-tune ${n}`,
        device: 'auto',
        optimizer: 'adam',
        hyperparameters: { ...DEFAULT_HYPERPARAMETERS, loadPretrained: true },
      }
    case 'ensemble':
      return {
        kind,
        label: `Ensemble ${n}`,
        device: 'auto',
        ensembleKind: 'join',
        combine: 'mean',
        memberSlots: 2,
      }
    case 'evaluate':
      return { kind, label: `Evaluate ${n}`, device: 'auto' }
  }
}

/** Weight out ports for Train / Fine-tune from a connected data split. */
export function weightOutPorts(data: PipelineDataState | undefined): Array<{
  id: string
  label: string
  fold: number | null
}> {
  if (!data) {
    return [{ id: 'weights', label: 'weights', fold: null }]
  }
  if (data.splitStrategy === 'cv') {
    const folds = Math.max(2, Number(data.cvFolds) || 5)
    return Array.from({ length: folds }, (_, fold) => ({
      id: `weights_fold_${fold}`,
      label: `fold ${fold}`,
      fold,
    }))
  }
  return [{ id: 'weights', label: 'weights', fold: null }]
}

export function shellVarForPort(nodeId: string, handleId: string): string {
  const safeNode = nodeId.replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, '_$1')
  const safeHandle = handleId.replace(/[^A-Za-z0-9_]/g, '_')
  return `STEP_${safeNode}_${safeHandle}`.toUpperCase()
}

export function summarizeData(data: PipelineDataState): string {
  const parts: string[] = []
  for (const row of data.filterRows) {
    if (row.attribute && row.values.length > 0) {
      parts.push(`${row.attribute}=${row.values.slice(0, 2).join('|')}`)
    }
  }
  const filters = parts.length > 0 ? parts.slice(0, 2).join(', ') : 'all datasheets'
  if (data.splitStrategy === 'cv') {
    return `${filters} · cv×${data.cvFolds || '?'}`
  }
  return `${filters} · ${data.splitStrategy}`
}
