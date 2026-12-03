import {
  FILTER_LIST_FIELDS,
  FILTER_RANGE_FIELDS,
} from '@apps/database/config/exportAttributes'
import type { SplitExportParams } from '@apps/ensemble/config/splitParams'
import type {
  EnsembleRequest,
  EvaluationRequest,
  TrainingRequest,
} from '@apps/ensemble/services/api'

/**
 * Shell-quote a value. Values that only contain shell-safe characters and `$VAR`
 * / `${VAR}` expansions (for pipeline weight chaining) stay unquoted.
 */
export function shellQuote(value: string): string {
  if (/^\$[A-Za-z_][A-Za-z0-9_]*$/.test(value) || /^\$\{[A-Za-z_][A-Za-z0-9_]*\}$/.test(value)) {
    return value
  }
  // e.g. deepprime:$STEP_base_WEIGHTS:1
  if (
    value.includes('$') &&
    /^[A-Za-z0-9_.:${}-]+$/.test(value) &&
    !value.includes("'")
  ) {
    return value
  }
  return `'${value.replace(/'/g, `'\\''`)}'`
}

function flagName(field: string): string {
  return `--${field.replace(/_/g, '-')}`
}

function appendArgs(parts: string[], ...tokens: Array<string | number | boolean | null | undefined>) {
  for (const token of tokens) {
    if (token === null || token === undefined) continue
    parts.push(typeof token === 'string' ? token : String(token))
  }
}

function appendFilterFlags(
  parts: string[],
  request: Record<string, unknown>
): void {
  for (const field of FILTER_LIST_FIELDS) {
    const values = request[field]
    if (!Array.isArray(values) || values.length === 0) continue
    for (const value of values) {
      appendArgs(parts, flagName(field), shellQuote(String(value)))
    }
  }
  for (const field of FILTER_RANGE_FIELDS) {
    const value = request[field]
    if (value === null || value === undefined || value === '') continue
    appendArgs(parts, flagName(field), String(value))
  }
}

function appendSplitFlags(parts: string[], split: SplitExportParams | undefined): void {
  if (!split) return
  if (split.split_strategy) {
    appendArgs(parts, '--split-strategy', split.split_strategy)
  }
  if (split.train_pct != null) appendArgs(parts, '--train-pct', String(split.train_pct))
  if (split.val_pct != null) appendArgs(parts, '--val-pct', String(split.val_pct))
  if (split.test_pct != null) appendArgs(parts, '--test-pct', String(split.test_pct))
  if (split.cv_folds != null) appendArgs(parts, '--cv-folds', String(split.cv_folds))
  if (split.use_original_fold) {
    appendArgs(parts, '--use-original-fold')
  } else {
    appendArgs(parts, '--no-use-original-fold')
  }
  if (split.original_fold_test_value != null) {
    appendArgs(parts, '--original-fold-test-value', String(split.original_fold_test_value))
  }
  if (split.split_random_state != null) {
    appendArgs(parts, '--split-random-state', String(split.split_random_state))
  }
  if (split.merge) appendArgs(parts, '--merge')
}

function hyperparametersForCli(
  hyperparameters: Record<string, unknown> | undefined
): { json: Record<string, unknown> | null; pretrainedWeights: string | null } {
  if (!hyperparameters || Object.keys(hyperparameters).length === 0) {
    return { json: null, pretrainedWeights: null }
  }
  const copy = { ...hyperparameters }
  let pretrainedWeights: string | null = null
  if (copy.load_pretrained && typeof copy.weights === 'string' && copy.weights) {
    pretrainedWeights = copy.weights
    delete copy.load_pretrained
    delete copy.weights
  }
  return {
    json: Object.keys(copy).length > 0 ? copy : null,
    pretrainedWeights,
  }
}

export function trainingRequestToPeen(request: TrainingRequest): string {
  const parts = ['peen', 'train']
  appendArgs(parts, '--model', shellQuote(request.model_name))
  if (request.dataset_source && request.dataset_source !== 'pe-db') {
    appendArgs(parts, '--dataset-source', shellQuote(request.dataset_source))
  }
  appendArgs(parts, '--dataset-name', shellQuote(request.dataset_name))
  appendFilterFlags(parts, request as unknown as Record<string, unknown>)
  appendSplitFlags(parts, request.split)
  const { json, pretrainedWeights } = hyperparametersForCli(request.hyperparameters)
  if (json) {
    appendArgs(parts, '--hyperparameters-json', shellQuote(JSON.stringify(json)))
  }
  if (request.hyperparameter_mode && request.hyperparameter_mode !== 'merge') {
    appendArgs(parts, '--hyperparameter-mode', request.hyperparameter_mode)
  }
  if (pretrainedWeights) {
    appendArgs(parts, '--pretrained-weights', shellQuote(pretrainedWeights))
  }
  if (request.model_kwargs && Object.keys(request.model_kwargs).length > 0) {
    appendArgs(parts, '--model-kwargs-json', shellQuote(JSON.stringify(request.model_kwargs)))
  }
  if (request.notes) appendArgs(parts, '--notes', shellQuote(request.notes))
  if (request.device) appendArgs(parts, '--device', shellQuote(request.device))
  return parts.join(' ')
}

export function evaluationRequestToPeen(request: EvaluationRequest): string {
  const parts = ['peen', 'evaluate']
  appendArgs(parts, '--model', shellQuote(request.model_name))
  appendArgs(parts, '--weights', shellQuote(request.weights))
  if (request.benchmark_name) {
    appendArgs(parts, '--benchmark-name', shellQuote(request.benchmark_name))
  }
  if (request.auto_training_benchmark === false) {
    appendArgs(parts, '--custom-benchmark')
    appendFilterFlags(parts, request as unknown as Record<string, unknown>)
    appendSplitFlags(parts, request.split)
  }
  if (request.allow_data_leak) appendArgs(parts, '--allow-data-leak')
  if (request.device) appendArgs(parts, '--device', shellQuote(request.device))
  return parts.join(' ')
}

export function ensembleRequestToPeen(request: EnsembleRequest): string {
  const parts = ['peen', 'ensemble']
  appendArgs(parts, '--ensemble-name', shellQuote(request.ensemble_name))
  if (request.kind && request.kind !== 'join') {
    appendArgs(parts, '--kind', request.kind)
  }
  if (request.combine) appendArgs(parts, '--combine', request.combine)
  if (request.combine_options && Object.keys(request.combine_options).length > 0) {
    appendArgs(
      parts,
      '--combine-options-json',
      shellQuote(JSON.stringify(request.combine_options))
    )
  }
  for (const member of request.members) {
    let spec = `${member.model_name}:${member.weights}`
    if (member.member_weight != null) {
      spec = `${spec}:${member.member_weight}`
    }
    appendArgs(parts, '--member', shellQuote(spec))
  }
  appendFilterFlags(parts, request as unknown as Record<string, unknown>)
  appendSplitFlags(parts, request.split)
  if (request.allow_data_leak) appendArgs(parts, '--allow-data-leak')
  if (request.device) appendArgs(parts, '--device', shellQuote(request.device))
  return parts.join(' ')
}

export function formatPeenCommands(commands: string[]): string {
  return commands.filter(Boolean).join('\n')
}
