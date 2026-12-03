/** ARC-style experiment catalog.

Conditions match `scripts/experiments/scratch-benchmark/_common.sh`.
Search ranges match `services/pe-ensemble/pe_ensemble/training/search_spaces.py`.
Fixed training knobs match `model_baselines.py` under hyperparameter mode `replace`,
which is what the datasheet-benchmark runner uses. Epochs are a backstop;
early stopping is the real stop. Optuna does not search them.
*/

export type MetricName = 'pearson' | 'spearman'

export interface ProtocolSpec {
  name: 'holdout_3'
  trainPct: number
  valPct: number
  testPct: number
  baseSeed: number
  nSeeds: number
  nTrials: number
  loadPretrained: boolean
}

export interface FixedParam {
  key: string
  label: string
  value: string
}

export interface SearchedParam {
  key: string
  label: string
  range: string
}

export interface ModelSpec {
  id: string
  label: string
  objective: string
  /** Training baseline. `load_pretrained` and `seed` are added from the protocol. */
  fixed: FixedParam[]
  searched: SearchedParam[]
}

export interface ConditionSpec {
  id: string
  /** Short column label on the heatmap. */
  column: string
  group: string
  study: string
  datasets: string[]
  cellLine: string
  peSystem: string
}

export const ARC_PROTOCOL: ProtocolSpec = {
  name: 'holdout_3',
  trainPct: 0.7,
  valPct: 0.15,
  testPct: 0.15,
  baseSeed: 42,
  nSeeds: 3,
  nTrials: 10,
  loadPretrained: false,
}

const STOP = [
  { key: 'early_stopping_patience', label: 'Early stopping patience', value: '10' },
  { key: 'early_stopping_min_delta', label: 'Early stopping min delta', value: '0' },
] as const

export const MODELS: ModelSpec[] = [
  {
    id: 'deepprime',
    label: 'DeepPrime',
    objective: 'cv.neg_mean_best_val_loss (maximize)',
    fixed: [
      { key: 'epochs', label: 'Max epochs', value: '100' },
      { key: 'grad_clip', label: 'Grad clip', value: '1' },
      ...STOP,
      { key: 'reshuffle_each_epoch', label: 'Reshuffle each epoch', value: 'true' },
    ],
    searched: [
      { key: 'lr', label: 'Learning rate', range: '1e-5 – 1e-3, log' },
      { key: 'weight_decay', label: 'Weight decay', range: '1e-6 – 1e-2, log' },
      { key: 'batch_size', label: 'Batch size', range: '64, 128, 256' },
      { key: 'hidden_size', label: 'Hidden size', range: '64, 128, 256' },
      { key: 'num_layers', label: 'Layers', range: '1, 2, 3' },
    ],
  },
  {
    id: 'oped',
    label: 'OPED',
    objective: 'cv.mean_val_spearman (maximize)',
    fixed: [
      { key: 'model_variant', label: 'Architecture', value: 'encoder_decoder' },
      { key: 'epoch_num', label: 'Max epochs', value: '100' },
      { key: 'grad_clip', label: 'Grad clip', value: '1' },
      ...STOP,
      { key: 'reshuffle_each_epoch', label: 'Reshuffle each epoch', value: 'true' },
    ],
    searched: [
      { key: 'lr', label: 'Learning rate', range: '1e-5 – 1e-3, log' },
      { key: 'weight_decay', label: 'Weight decay', range: '1e-6 – 1e-2, log' },
      { key: 'batch_size', label: 'Batch size', range: '64, 128, 256' },
      { key: 'embedding_size', label: 'Embedding size', range: '32, 64, 128' },
      { key: 'ffn_dim', label: 'FFN width', range: '1024, 2048' },
      { key: 'encoder_layers', label: 'Encoder layers', range: '4, 6' },
      { key: 'nhead', label: 'Heads', range: '4, 8' },
      { key: 'dropout', label: 'Dropout', range: '0.05 – 0.3' },
    ],
  },
  {
    id: 'pridict2',
    label: 'PRIDICT2',
    objective: 'cv.mean_averageedited_spearman (maximize)',
    fixed: [
      { key: 'num_epochs', label: 'Max epochs', value: '100' },
      ...STOP,
      { key: 'loss_func', label: 'Loss', value: 'MSEloss' },
      { key: 'y_ref', label: 'Target', value: 'averageedited' },
    ],
    searched: [
      { key: 'lr', label: 'Learning rate', range: '1e-5 – 1e-3, log' },
      { key: 'weight_decay', label: 'Weight decay', range: '1e-6 – 1e-2, log' },
      { key: 'batch_size', label: 'Batch size', range: '128, 256, 512, 1024' },
      { key: 'embed_dim', label: 'Embedding dim', range: '32, 64, 128' },
      { key: 'num_hidden_layers', label: 'Hidden layers', range: '1, 2, 3' },
      { key: 'p_dropout', label: 'Dropout', range: '0.05 – 0.45' },
    ],
  },
  {
    id: 'pe_uncert',
    label: 'crispAIPE',
    objective: 'val_spearman (maximize)',
    fixed: [
      { key: 'epochs', label: 'Max epochs', value: '100' },
      { key: 'early_stopping_patience', label: 'Early stopping patience', value: '12' },
    ],
    searched: [
      { key: 'lr', label: 'Learning rate', range: '1e-5 – 1e-3, log' },
      { key: 'weight_decay', label: 'Weight decay', range: '1e-6 – 1e-2, log' },
      { key: 'batch_size', label: 'Batch size', range: '32, 64, 128' },
      { key: 'dropout', label: 'Dropout', range: '0, 0.1, 0.2' },
    ],
  },
]

export const SCRATCH_MODEL_IDS = ['deepprime', 'oped', 'pridict2']

/** Same panel order as the from-scratch heatmap in the write-up. */
export const CONDITIONS: ConditionSpec[] = [
  {
    id: 'deeppe-pooled',
    column: 'HEK',
    group: 'DeepPE',
    study: 'deeppe',
    datasets: ['deeppe-ht', 'deeppe-type', 'deeppe-position', 'deeppe-endo'],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'deepprime-clinvar',
    column: 'ClinVar',
    group: 'DeepPrime',
    study: 'deepprime',
    datasets: ['deepprime-clinvar'],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'pridict1-library1',
    column: 'Library 1',
    group: 'PRIDICT1',
    study: 'pridict1',
    datasets: ['library1'],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'pridict2-library-diverse__hek293t',
    column: 'HEK',
    group: 'Library-Diverse',
    study: 'pridict2',
    datasets: ['library-diverse'],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'pridict2-library-diverse__k562',
    column: 'K562',
    group: 'Library-Diverse',
    study: 'pridict2',
    datasets: ['library-diverse'],
    cellLine: 'k562',
    peSystem: 'pe2',
  },
  {
    id: 'pridict2-library-diverse__k562mlh1dn',
    column: 'MLH1dn',
    group: 'Library-Diverse',
    study: 'pridict2',
    datasets: ['library-diverse'],
    cellLine: 'k562mlh1dn',
    peSystem: 'pe2',
  },
  {
    id: 'minsepie-insert-pooled',
    column: 'HEK PE2',
    group: 'MinSePIE',
    study: 'minsepie',
    datasets: [
      'library-insert-set12',
      'library-insert-18nt',
      'library-insert-codon-variant',
      'library-insert-codon-hek3',
    ],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'optiprime-lib-mmr__hek293t__pe2',
    column: 'HEK PE2',
    group: 'Lib-MMR',
    study: 'optiprime',
    datasets: ['lib-mmr'],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'optiprime-lib-mmr__hek293t__pe4',
    column: 'HEK PE4',
    group: 'Lib-MMR',
    study: 'optiprime',
    datasets: ['lib-mmr'],
    cellLine: 'hek293t',
    peSystem: 'pe4',
  },
  {
    id: 'optiprime-lib-mmr__hela__pe2',
    column: 'HeLa PE2',
    group: 'Lib-MMR',
    study: 'optiprime',
    datasets: ['lib-mmr'],
    cellLine: 'hela',
    peSystem: 'pe2',
  },
  {
    id: 'optiprime-lib-mmr__hela__pe4',
    column: 'HeLa PE4',
    group: 'Lib-MMR',
    study: 'optiprime',
    datasets: ['lib-mmr'],
    cellLine: 'hela',
    peSystem: 'pe4',
  },
  {
    id: 'optiprime-lib-cv__hek293t__pe2',
    column: 'HEK PE2',
    group: 'Lib-CV',
    study: 'optiprime',
    datasets: ['lib-cv'],
    cellLine: 'hek293t',
    peSystem: 'pe2',
  },
  {
    id: 'optiprime-lib-cv__hek293t__pe4',
    column: 'HEK PE4',
    group: 'Lib-CV',
    study: 'optiprime',
    datasets: ['lib-cv'],
    cellLine: 'hek293t',
    peSystem: 'pe4',
  },
  {
    id: 'optiprime-lib-cv__hela__pe2',
    column: 'HeLa PE2',
    group: 'Lib-CV',
    study: 'optiprime',
    datasets: ['lib-cv'],
    cellLine: 'hela',
    peSystem: 'pe2',
  },
  {
    id: 'optiprime-lib-cv__hela__pe4',
    column: 'HeLa PE4',
    group: 'Lib-CV',
    study: 'optiprime',
    datasets: ['lib-cv'],
    cellLine: 'hela',
    peSystem: 'pe4',
  },
]

export const GROUP_COLORS: Record<string, string> = {
  DeepPE: '#4E79A7',
  DeepPrime: '#F28E2B',
  PRIDICT1: '#E15759',
  'Library-Diverse': '#76B7B2',
  MinSePIE: '#FF9DA7',
  'Lib-MMR': '#59A14F',
  'Lib-CV': '#B07AA1',
}

export const MODEL_COLORS: Record<string, string> = {
  deepprime: '#4E79A7',
  oped: '#F28E2B',
  pridict2: '#E15759',
  pe_uncert: '#76B7B2',
}

const CELL_LABELS: Record<string, string> = {
  hek293t: 'HEK293T',
  k562: 'K562',
  k562mlh1dn: 'K562-MLH1dn',
  hela: 'HeLa',
}

const PE_LABELS: Record<string, string> = {
  pe2: 'PE2',
  pe4: 'PE4',
}

export function modelById(id: string): ModelSpec | undefined {
  return MODELS.find((model) => model.id === id)
}

export function conditionById(id: string): ConditionSpec | undefined {
  return CONDITIONS.find((condition) => condition.id === id)
}

export function modelsInOrder(ids: string[]): ModelSpec[] {
  const wanted = new Set(ids)
  return MODELS.filter((model) => wanted.has(model.id))
}

export function conditionsInOrder(ids: string[]): ConditionSpec[] {
  const wanted = new Set(ids)
  return CONDITIONS.filter((condition) => wanted.has(condition.id))
}

export interface ConditionGroup {
  group: string
  color: string
  conditions: ConditionSpec[]
}

export function conditionGroups(ids: string[]): ConditionGroup[] {
  const groups: ConditionGroup[] = []
  for (const condition of conditionsInOrder(ids)) {
    const last = groups[groups.length - 1]
    if (!last || last.group !== condition.group) {
      groups.push({
        group: condition.group,
        color: GROUP_COLORS[condition.group] ?? '#8A756C',
        conditions: [condition],
      })
    } else {
      last.conditions.push(condition)
    }
  }
  return groups
}

export function cellLineLabel(cellLine: string): string {
  return CELL_LABELS[cellLine] ?? cellLine
}

export function peSystemLabel(peSystem: string): string {
  return PE_LABELS[peSystem] ?? peSystem
}

export function datasetSummary(condition: ConditionSpec): string {
  if (condition.datasets.length <= 1) return condition.datasets[0] ?? condition.id
  return `${condition.datasets[0]} + ${condition.datasets.length - 1}`
}

export function protocolSeeds(protocol: ProtocolSpec): number[] {
  const count = Math.max(0, Math.round(protocol.nSeeds))
  const base = Math.round(protocol.baseSeed)
  return Array.from({ length: count }, (_, index) => base + index)
}

export function formatSeedList(seeds: number[]): string {
  if (seeds.length === 0) return 'none'
  const contiguous = seeds.every((seed, index) => index === 0 || seed === seeds[index - 1] + 1)
  if (contiguous && seeds.length > 6) {
    return `${seeds[0]}–${seeds[seeds.length - 1]} (${seeds.length} seeds)`
  }
  return seeds.join(', ')
}

export function formatPct(value: number): string {
  const pct = value * 100
  return Number.isInteger(pct) ? String(pct) : pct.toFixed(1)
}

export function splitSumsToOne(protocol: ProtocolSpec): boolean {
  return Math.abs(protocol.trainPct + protocol.valPct + protocol.testPct - 1) < 1e-6
}

export function protocolMatchesRecorded(protocol: ProtocolSpec): boolean {
  return (
    protocol.name === ARC_PROTOCOL.name &&
    protocol.loadPretrained === ARC_PROTOCOL.loadPretrained &&
    Math.round(protocol.baseSeed) === ARC_PROTOCOL.baseSeed &&
    Math.round(protocol.nSeeds) === ARC_PROTOCOL.nSeeds &&
    Math.round(protocol.nTrials) === ARC_PROTOCOL.nTrials &&
    Math.abs(protocol.trainPct - ARC_PROTOCOL.trainPct) < 1e-9 &&
    Math.abs(protocol.valPct - ARC_PROTOCOL.valPct) < 1e-9 &&
    Math.abs(protocol.testPct - ARC_PROTOCOL.testPct) < 1e-9
  )
}

export function protocolSummary(protocol: ProtocolSpec): string {
  const seeds = formatSeedList(protocolSeeds(protocol))
  const init = protocol.loadPretrained ? 'fine-tune' : 'from scratch'
  return `holdout ${formatPct(protocol.trainPct)}/${formatPct(protocol.valPct)}/${formatPct(protocol.testPct)} · seeds ${seeds} · ${Math.round(protocol.nTrials)} Optuna trials · ${init}`
}

export function fixedParamsFor(model: ModelSpec, protocol: ProtocolSpec): FixedParam[] {
  return [
    ...model.fixed,
    {
      key: 'load_pretrained',
      label: 'Load pretrained',
      value: protocol.loadPretrained ? 'true' : 'false',
    },
    {
      key: 'seed',
      label: 'Split and init seed',
      value: formatSeedList(protocolSeeds(protocol)),
    },
  ]
}

export function textOnColor(hex: string): string {
  const raw = hex.replace('#', '')
  const r = parseInt(raw.slice(0, 2), 16)
  const g = parseInt(raw.slice(2, 4), 16)
  const b = parseInt(raw.slice(4, 6), 16)
  const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
  return luminance < 0.55 ? '#FFFFFF' : '#222222'
}
