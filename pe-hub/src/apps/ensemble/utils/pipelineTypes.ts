import type { AttributeFilterRow, SplitStrategy } from '@apps/database/config/exportAttributes'
import type { CombineMethod } from '@apps/ensemble/config/combineMethods'
import type { EnsembleKind } from '@apps/ensemble/services/api'
import {
  DEFAULT_HYPERPARAMETERS,
  type HyperparameterFormState,
} from '@apps/ensemble/components/TrainingHyperparametersPanel'

export type PipelineStepKind = 'train' | 'fine_tune' | 'tune' | 'ensemble' | 'evaluate'

export type PipelineMemberSource =
  | { source: 'step'; stepId: string; memberWeight: string }
  | {
      source: 'registry'
      modelName: string
      weightsId: string
      memberWeight: string
    }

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

export interface PipelineStep {
  id: string
  kind: PipelineStepKind
  label: string
  expanded: boolean
  modelName: string
  device: string
  data: PipelineDataState
  hyperparameters: HyperparameterFormState
  /** fine_tune / evaluate / tune: prior producing step */
  weightsFromStepId?: string
  /** evaluate / fine_tune: pin registry id when not using a prior step */
  weightsId?: string
  nTrials?: number
  ensembleKind: EnsembleKind
  combine: CombineMethod
  combineOptions: Record<string, unknown>
  members: PipelineMemberSource[]
}

export const PRODUCING_KINDS: PipelineStepKind[] = ['train', 'fine_tune', 'tune']

export function newStepId(): string {
  return `s${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`
}

export function shellVarForStep(stepId: string): string {
  const safe = stepId.replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, '_$1')
  return `STEP_${safe}_WEIGHTS`
}

export function defaultDataState(mode: 'train' | 'eval'): PipelineDataState {
  if (mode === 'train') {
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
  return {
    filterRows: [],
    splitStrategy: 'holdout_2',
    trainPct: '0.8',
    valPct: '0.15',
    testPct: '0.2',
    cvFolds: '5',
    useOriginalFold: true,
    originalFoldTestValue: '-1',
    splitRandomState: '42',
  }
}

export function createPipelineStep(kind: PipelineStepKind, index: number): PipelineStep {
  const dataMode = kind === 'train' || kind === 'fine_tune' || kind === 'tune' ? 'train' : 'eval'
  return {
    id: newStepId(),
    kind,
    label: `${kind.replace('_', ' ')} ${index + 1}`,
    expanded: true,
    modelName: 'deepprime',
    device: 'auto',
    data: defaultDataState(dataMode),
    hyperparameters: { ...DEFAULT_HYPERPARAMETERS },
    nTrials: 20,
    ensembleKind: 'join',
    combine: 'mean',
    combineOptions: { trim_count: 1 },
    members: [],
  }
}

export function stepKindLabel(kind: PipelineStepKind): string {
  switch (kind) {
    case 'fine_tune':
      return 'Fine-tune'
    case 'tune':
      return 'Tune (HPO)'
    default:
      return kind.charAt(0).toUpperCase() + kind.slice(1)
  }
}
