import recorded from '@apps/ensemble/experiments/scratchHoldoutRuns.json'
import {
  protocolMatchesRecorded,
  protocolSeeds,
  type MetricName,
  type ProtocolSpec,
} from '@apps/ensemble/experiments/catalog'

export interface RecordedSeed {
  model: string
  bench: string
  seed: number
  runId: string
  weightsId: string
  pearson: number
  spearman: number
  mse: number
  bestTrial: number
  bestValue: number
}

export interface ExperimentSpec {
  id: string
  name: string
  modelIds: string[]
  conditionIds: string[]
  protocol: ProtocolSpec
  source: 'recorded' | 'draft' | 'saved' | 'synced'
  /** Optional explicit seed runs (e.g. synced from the user's experiments directory). */
  runs?: RecordedSeed[]
}

export interface SeedPoint {
  seed: number
  pearson: number
  spearman: number
  mse: number
  bestTrial: number
  bestValue: number
  runId: string
  weightsId: string
}

export interface SummaryStat {
  mean: number
  std: number
  n: number
}

export interface MatrixCell {
  modelId: string
  conditionId: string
  seeds: number[]
  points: SeedPoint[]
  pearson: SummaryStat | null
  spearman: SummaryStat | null
}

const RECORDED_RUNS = recorded.runs as RecordedSeed[]

const runsByCell = new Map<string, RecordedSeed[]>()
for (const run of RECORDED_RUNS) {
  const key = `${run.model}\0${run.bench}`
  const list = runsByCell.get(key)
  if (list) list.push(run)
  else runsByCell.set(key, [run])
}

export function recordedRunCount(): number {
  return RECORDED_RUNS.length
}

export function sampleStdev(values: number[]): number {
  if (values.length < 2) return 0
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length
  const squareSum = values.reduce((sum, value) => sum + (value - mean) ** 2, 0)
  return Math.sqrt(squareSum / (values.length - 1))
}

export function summarize(values: number[]): SummaryStat | null {
  if (values.length === 0) return null
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length
  return { mean, std: sampleStdev(values), n: values.length }
}

export function formatMeanStd(stat: SummaryStat | null): string {
  if (!stat) return '—'
  return `${stat.mean.toFixed(2)}±${stat.std.toFixed(2)}`
}

export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return '—'
  const abs = Math.abs(value)
  if (abs !== 0 && abs < 0.01) return value.toExponential(2)
  if (abs >= 100) return value.toFixed(1)
  return value.toFixed(3)
}

function pointsFor(
  modelId: string,
  conditionId: string,
  protocol: ProtocolSpec,
  explicitRuns?: RecordedSeed[]
): SeedPoint[] {
  if (explicitRuns) {
    return explicitRuns
      .filter((run) => run.model === modelId && run.bench === conditionId)
      .sort((a, b) => a.seed - b.seed)
      .map((run) => ({
        seed: run.seed,
        pearson: run.pearson,
        spearman: run.spearman,
        mse: run.mse,
        bestTrial: run.bestTrial,
        bestValue: run.bestValue,
        runId: run.runId,
        weightsId: run.weightsId,
      }))
  }
  if (!protocolMatchesRecorded(protocol)) return []
  const wanted = new Set(protocolSeeds(protocol))
  const runs = runsByCell.get(`${modelId}\0${conditionId}`) ?? []
  return runs
    .filter((run) => wanted.has(run.seed))
    .sort((a, b) => a.seed - b.seed)
    .map((run) => ({
      seed: run.seed,
      pearson: run.pearson,
      spearman: run.spearman,
      mse: run.mse,
      bestTrial: run.bestTrial,
      bestValue: run.bestValue,
      runId: run.runId,
      weightsId: run.weightsId,
    }))
}

export function buildMatrix(spec: ExperimentSpec): MatrixCell[] {
  const seeds = protocolSeeds(spec.protocol)
  const cells: MatrixCell[] = []
  for (const conditionId of spec.conditionIds) {
    for (const modelId of spec.modelIds) {
      const points = pointsFor(modelId, conditionId, spec.protocol, spec.runs)
      cells.push({
        modelId,
        conditionId,
        seeds,
        points,
        pearson: summarize(points.map((point) => point.pearson)),
        spearman: summarize(points.map((point) => point.spearman)),
      })
    }
  }
  return cells
}

export function cellLookup(cells: MatrixCell[]): Map<string, MatrixCell> {
  return new Map(cells.map((cell) => [`${cell.modelId}\0${cell.conditionId}`, cell]))
}

export function statFor(cell: MatrixCell | undefined, metric: MetricName): SummaryStat | null {
  if (!cell) return null
  return metric === 'pearson' ? cell.pearson : cell.spearman
}

export function filledCellCount(cells: MatrixCell[]): number {
  return cells.filter((cell) => cell.pearson !== null).length
}

const POLE = { r: 0x1f, g: 0x4e, b: 0x79 }

export function correlationColor(value: number): string {
  const t = Math.min(1, Math.max(0, value))
  const channel = (start: number, end: number) => Math.round(start + (end - start) * t)
  const r = channel(255, POLE.r)
  const g = channel(255, POLE.g)
  const b = channel(255, POLE.b)
  return `rgb(${r}, ${g}, ${b})`
}

export function correlationTextColor(value: number): string {
  const t = Math.min(1, Math.max(0, value))
  const r = 255 + (POLE.r - 255) * t
  const g = 255 + (POLE.g - 255) * t
  const b = 255 + (POLE.b - 255) * t
  const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
  return luminance < 0.55 ? '#FFFFFF' : '#222222'
}
