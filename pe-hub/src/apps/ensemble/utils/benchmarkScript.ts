import {
  ARC_PROTOCOL,
  CONDITIONS,
  MODELS,
  type ProtocolSpec,
} from '@apps/ensemble/experiments/catalog'
import type { ExperimentSpec, RecordedSeed } from '@apps/ensemble/experiments/matrix'
import type { SyncedBenchmarkFile } from '@config/desktop'

export type BenchmarkRunMode = 'local' | 'cluster'

export interface BenchmarkScriptOptions {
  name: string
  modelIds: string[]
  conditionIds: string[]
  protocol: ProtocolSpec
  mode: BenchmarkRunMode
  experimentsDir: string
  remoteHost?: string
  remoteResultsDir?: string
  /** App bundle or repository root that contains `scripts/experiments`. */
  scriptsRoot?: string
}

export function slugifyBenchmarkName(name: string): string {
  const cleaned = name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
  return cleaned || 'custom-benchmark'
}

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`
}

export function buildBenchmarkRsyncCommand(options: {
  name: string
  experimentsDir: string
  remoteHost?: string
  remoteResultsDir?: string
}): string {
  const slug = slugifyBenchmarkName(options.name)
  const localBase = options.experimentsDir.trim().replace(/\/+$/, '') || './experiments'
  const localTarget = `${localBase}/${slug}`
  const host = options.remoteHost?.trim() || 'user@cluster'
  const remoteBase =
    options.remoteResultsDir?.trim().replace(/\/+$/, '') ||
    `$DATA/pe-hub/scripts/experiments/scratch-benchmark/results/${slug}`

  return `mkdir -p ${shellQuote(localTarget)} && rsync -avz --progress ${shellQuote(`${host}:${remoteBase}/`)} ${shellQuote(`${localTarget}/`)}`
}

export function buildBenchmarkRunScript(options: BenchmarkScriptOptions): string {
  const slug = slugifyBenchmarkName(options.name)
  const models = options.modelIds.join(' ')
  const benchmarks = options.conditionIds.join(' ')
  const experimentsDir = options.experimentsDir.trim() || './experiments'
  const nSeeds = Math.max(1, Math.round(options.protocol.nSeeds))
  const nTrials = Math.max(1, Math.round(options.protocol.nTrials))
  const baseSeed = Math.round(options.protocol.baseSeed)
  const loadPretrained = options.protocol.loadPretrained ? 'true' : 'false'

  const header = [
    '#!/usr/bin/env bash',
    'set -euo pipefail',
    '',
    `# PE Hub benchmark design: ${options.name.trim() || slug}`,
    `# Protocol: holdout_3 (${options.protocol.trainPct}/${options.protocol.valPct}/${options.protocol.testPct}), seeds=${nSeeds} (base ${baseSeed}), trials=${nTrials}, load_pretrained=${loadPretrained}`,
    `export RUN_ID=${shellQuote(slug)}`,
    `export MODELS=${shellQuote(models)}`,
    `export BENCHMARKS=${shellQuote(benchmarks)}`,
    `export PROTOCOL="holdout_3"`,
    `export N_SEEDS="${nSeeds}"`,
    `export N_TRIALS="${nTrials}"`,
    `export SPLIT_RANDOM_STATE="${baseSeed}"`,
    `export LOAD_PRETRAINED="${loadPretrained}"`,
    `export EXPERIMENTS_ROOT=${shellQuote(experimentsDir)}`,
    '',
  ]

  if (options.mode === 'local') {
    const scriptsRoot = options.scriptsRoot?.trim().replace(/\/+$/, '')
    const tune = scriptsRoot
      ? shellQuote(`${scriptsRoot}/scripts/experiments/scratch-benchmark/01_tune_matrix.sh`)
      : './scripts/experiments/scratch-benchmark/01_tune_matrix.sh'
    const evaluate = scriptsRoot
      ? shellQuote(`${scriptsRoot}/scripts/experiments/scratch-benchmark/03_evaluate_matrix.sh`)
      : './scripts/experiments/scratch-benchmark/03_evaluate_matrix.sh'
    const directResults = scriptsRoot
      ? [
          '# Results are written straight into the experiments folder.',
          'export RESULTS_DIR="$EXPERIMENTS_ROOT/$RUN_ID"',
          'export STATE_DIR="$EXPERIMENTS_ROOT/$RUN_ID/.state"',
          'mkdir -p "$RESULTS_DIR" "$STATE_DIR"',
          '',
        ]
      : []
    const sync = scriptsRoot
      ? ['# summary.csv and per-cell logs are already in "$RESULTS_DIR".', '']
      : [
          '# 3) Sync results into the PE Hub experiments directory',
          `mkdir -p "$EXPERIMENTS_ROOT/$RUN_ID"`,
          `rsync -avz "scripts/experiments/scratch-benchmark/results/$RUN_ID/" "$EXPERIMENTS_ROOT/$RUN_ID/"`,
          '',
        ]
    return [
      ...header,
      ...directResults,
      '# 1) Run HPO + final train + test evaluation locally',
      tune,
      '',
      '# 2) Aggregate summary.csv across completed cells',
      evaluate,
      '',
      ...sync,
    ].join('\n')
  }

  const rsyncCmd = buildBenchmarkRsyncCommand({
    name: options.name,
    experimentsDir,
    remoteHost: options.remoteHost,
    remoteResultsDir: options.remoteResultsDir,
  })

  return [
    ...header,
    '# 1) On the cluster login node, load cluster settings and submit seed jobs',
    'source scripts/cluster/oxford-arc/env.sh',
    './scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh',
    '',
    '# 2) After GPU jobs finish, aggregate summary.csv on the cluster:',
    '# RUN_ID="$RUN_ID" ./scripts/cluster/oxford-arc/submit.sh 03_evaluate_matrix.sh',
    '',
    '# 3) On your local machine, rsync finished results into PE Hub:',
    `# ${rsyncCmd}`,
    '',
  ].join('\n')
}

export function downloadTextFile(filename: string, content: string, mime = 'text/x-shellscript') {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

function isValidSeedRecord(value: unknown): value is RecordedSeed {
  if (!value || typeof value !== 'object') return false
  const row = value as Record<string, unknown>
  return (
    typeof row.model === 'string' &&
    typeof row.bench === 'string' &&
    typeof row.seed === 'number' &&
    Number.isFinite(row.seed) &&
    typeof row.pearson === 'number' &&
    Number.isFinite(row.pearson) &&
    typeof row.spearman === 'number' &&
    Number.isFinite(row.spearman)
  )
}

function parseCsvRuns(content: string, fallbackRunId: string): RecordedSeed[] {
  const lines = content
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
  if (lines.length < 2) return []

  const headers = lines[0].split(',').map((h) => h.trim().toLowerCase())
  const idx = (names: string[]) => headers.findIndex((h) => names.includes(h))

  const modelIdx = idx(['model', 'model_id', 'model_name'])
  const benchIdx = idx(['bench', 'benchmark', 'condition', 'condition_id'])
  const seedIdx = idx(['seed', 'repeat_seed', 'split_seed'])
  const pearsonIdx = idx(['pearson', 'test_pearson', 'pearson_r'])
  const spearmanIdx = idx(['spearman', 'test_spearman', 'spearman_r'])
  const mseIdx = idx(['mse', 'test_mse'])
  const runIdIdx = idx(['runid', 'run_id'])
  const weightsIdIdx = idx(['weightsid', 'weights_id'])
  const bestTrialIdx = idx(['besttrial', 'best_trial'])
  const bestValueIdx = idx(['bestvalue', 'best_value'])

  if (modelIdx < 0 || benchIdx < 0 || pearsonIdx < 0 || spearmanIdx < 0) {
    return []
  }

  const runs: RecordedSeed[] = []
  for (let i = 1; i < lines.length; i += 1) {
    const cols = lines[i].split(',').map((c) => c.trim())
    const model = cols[modelIdx]
    const bench = cols[benchIdx]
    const pearson = Number(cols[pearsonIdx])
    const spearman = Number(cols[spearmanIdx])
    if (!model || !bench || !Number.isFinite(pearson) || !Number.isFinite(spearman)) {
      continue
    }
    const seed = seedIdx >= 0 && Number.isFinite(Number(cols[seedIdx])) ? Number(cols[seedIdx]) : 42
    const mse = mseIdx >= 0 && Number.isFinite(Number(cols[mseIdx])) ? Number(cols[mseIdx]) : Number.NaN
    const bestTrial =
      bestTrialIdx >= 0 && Number.isFinite(Number(cols[bestTrialIdx]))
        ? Number(cols[bestTrialIdx])
        : 0
    const bestValue =
      bestValueIdx >= 0 && Number.isFinite(Number(cols[bestValueIdx]))
        ? Number(cols[bestValueIdx])
        : Number.NaN

    runs.push({
      model,
      bench,
      seed,
      runId: runIdIdx >= 0 && cols[runIdIdx] ? cols[runIdIdx] : fallbackRunId,
      weightsId: weightsIdIdx >= 0 && cols[weightsIdIdx] ? cols[weightsIdIdx] : '—',
      pearson,
      spearman,
      mse,
      bestTrial,
      bestValue,
    })
  }
  return runs
}

export function parseSyncedBenchmarkFile(file: SyncedBenchmarkFile): ExperimentSpec | null {
  let runs: RecordedSeed[] = []
  let customName = file.name

  if (file.kind === 'json') {
    try {
      const parsed = JSON.parse(file.content) as unknown
      if (Array.isArray(parsed)) {
        runs = parsed.filter(isValidSeedRecord)
      } else if (parsed && typeof parsed === 'object') {
        const obj = parsed as Record<string, unknown>
        if (typeof obj.name === 'string' && obj.name.trim()) {
          customName = obj.name.trim()
        }
        if (Array.isArray(obj.runs)) {
          runs = obj.runs.filter(isValidSeedRecord)
        }
      }
    } catch {
      return null
    }
  } else if (file.kind === 'csv') {
    runs = parseCsvRuns(file.content, file.name)
  }

  if (runs.length === 0) return null

  const knownModels = new Set(MODELS.map((m) => m.id))
  const knownConditions = new Set(CONDITIONS.map((c) => c.id))
  const modelIds = [...new Set(runs.map((r) => r.model))].filter((id) => knownModels.has(id))
  const conditionIds = [...new Set(runs.map((r) => r.bench))].filter((id) =>
    knownConditions.has(id)
  )
  if (modelIds.length === 0 || conditionIds.length === 0) return null

  const uniqueSeeds = [...new Set(runs.map((r) => r.seed))].sort((a, b) => a - b)
  const protocol: ProtocolSpec = {
    ...ARC_PROTOCOL,
    baseSeed: uniqueSeeds[0] ?? ARC_PROTOCOL.baseSeed,
    nSeeds: Math.max(1, uniqueSeeds.length),
  }

  return {
    id: file.id,
    name: customName,
    modelIds,
    conditionIds,
    protocol,
    source: 'synced',
    runs,
  }
}
