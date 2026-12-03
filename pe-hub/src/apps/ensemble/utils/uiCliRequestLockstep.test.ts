import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import {
  FILTER_LIST_FIELDS,
  FILTER_RANGE_FIELDS,
  type AttributeFilterRow,
  type FilterAttributeKey,
  type SplitStrategy,
} from '@apps/database/config/exportAttributes'
import { buildBenchmarkRequestForGroup } from '@apps/ensemble/utils/benchmarkRequest'
import { buildEnsembleRequestForGroup } from '@apps/ensemble/utils/ensembleRequest'
import {
  buildTrainingRequestForGroup,
  buildTrainingSplitParams,
} from '@apps/ensemble/utils/trainingRequest'
import type { CombineMethod, EnsembleKind } from '@apps/ensemble/services/api'

interface LockstepSplitInput {
  strategy: SplitStrategy
  train_pct: string
  val_pct: string
  test_pct: string
  cv_folds: string
  use_original_fold: boolean
  original_fold_test_value: string
  random_state: string
  batch: boolean
}

interface LockstepInput {
  model_name: string
  device: string
  weights: string
  hyperparameters: Record<string, unknown>
  kind: EnsembleKind
  combine: CombineMethod
  combine_options: Record<string, unknown>
  members: { model_name: string; weights: string; member_weight?: number }[]
  filter_rows: { attribute: FilterAttributeKey; values: string[] }[]
  split: LockstepSplitInput
}

interface LockstepFixture {
  input: LockstepInput
  payloads: {
    training: Record<string, unknown>
    evaluation: Record<string, unknown>
    ensemble: Record<string, unknown>
  }
}

function repoRoot(start: string): string {
  let dir = start
  for (let i = 0; i < 8; i += 1) {
    const marker = resolve(dir, 'packages/pe-common/pe_common')
    try {
      readFileSync(resolve(marker, '__init__.py'))
      return dir
    } catch {
      const parent = dirname(dir)
      if (parent === dir) break
      dir = parent
    }
  }
  throw new Error('Could not find the pe-hub repo root from the lockstep test')
}

const fixturePath = resolve(
  repoRoot(dirname(fileURLToPath(import.meta.url))),
  'packages/pe-common/tests/fixtures/ui_cli_request.json'
)

const fixture = JSON.parse(readFileSync(fixturePath, 'utf8')) as LockstepFixture

function filterRows(input: LockstepInput): AttributeFilterRow[] {
  return input.filter_rows.map((row) => ({
    id: row.attribute,
    attribute: row.attribute,
    values: row.values,
  }))
}

function splitParams(input: LockstepInput) {
  const split = input.split
  return buildTrainingSplitParams({
    strategy: split.strategy,
    trainPct: split.train_pct,
    valPct: split.val_pct,
    testPct: split.test_pct,
    cvFolds: split.cv_folds,
    useOriginalFold: split.use_original_fold,
    originalFoldTestValue: split.original_fold_test_value,
    randomState: split.random_state,
    batchTraining: split.batch,
  })
}

/** JSON body axios would send. Drops undefined keys such as omitted notes. */
function wire(value: unknown): unknown {
  return JSON.parse(JSON.stringify(value))
}

function selectedFilters(payload: Record<string, unknown>): Record<string, unknown> {
  const filters: Record<string, unknown> = {}
  for (const key of [...FILTER_LIST_FIELDS, ...FILTER_RANGE_FIELDS]) {
    if (key in payload) filters[key] = payload[key]
  }
  return filters
}

describe('ui and cli request lockstep', () => {
  const input = fixture.input
  const rows = filterRows(input)
  const split = splitParams(input)

  it('builds the shared training, evaluation, and ensemble payloads', () => {
    const training = wire(
      buildTrainingRequestForGroup({
        modelName: input.model_name,
        device: input.device,
        hyperparameters: input.hyperparameters,
        split,
        filterRows: rows,
      })
    )
    const evaluation = wire(
      buildBenchmarkRequestForGroup({
        modelName: input.model_name,
        device: input.device,
        weights: input.weights,
        split,
        filterRows: rows,
      })
    )
    const ensemble = wire(
      buildEnsembleRequestForGroup({
        ensembleName: 'unused',
        kind: input.kind,
        combine: input.combine,
        combineOptions: input.combine_options,
        members: input.members,
        device: input.device,
        split,
        filterRows: rows,
      })
    )

    expect(training).toEqual(fixture.payloads.training)
    expect(evaluation).toEqual(fixture.payloads.evaluation)
    expect(ensemble).toEqual(fixture.payloads.ensemble)
  })

  it('uses one split and one filter set on every payload', () => {
    const payloads = Object.values(fixture.payloads)
    const [first, ...rest] = payloads
    for (const payload of rest) {
      expect(payload.split).toEqual(first.split)
      expect(selectedFilters(payload)).toEqual(selectedFilters(first))
    }
  })
})
