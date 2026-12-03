import { buildHyperparametersPayload } from '@apps/ensemble/components/TrainingHyperparametersPanel'
import { buildBenchmarkRequestForGroup } from '@apps/ensemble/utils/benchmarkRequest'
import { buildEnsembleRequestForGroup } from '@apps/ensemble/utils/ensembleRequest'
import {
  ensembleRequestToPeen,
  evaluationRequestToPeen,
  trainingRequestToPeen,
} from '@apps/ensemble/utils/peenCommand'
import {
  PRODUCING_KINDS,
  shellVarForStep,
  type PipelineMemberSource,
  type PipelineStep,
} from '@apps/ensemble/utils/pipelineTypes'
import { buildTrainingRequestForGroup, buildTrainingSplitParams } from '@apps/ensemble/utils/trainingRequest'
import type { EnsembleMemberInput } from '@apps/ensemble/services/api'

const EXTRACT_WEIGHTS_FN = `extract_weights_id() {
  local log_file="\${1:?usage: extract_weights_id <logfile>}"
  local py
  py="$(command -v python 2>/dev/null || command -v python3)"
  if [[ -z "\${py}" ]]; then
    echo "Error: python not found for extract_weights_id" >&2
    return 1
  fi
  "\${py}" -c '
import json, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
decoder = json.JSONDecoder()
last = None
idx = 0
while True:
    start = text.find("{", idx)
    if start < 0:
        break
    try:
        obj, end = decoder.raw_decode(text, start)
    except json.JSONDecodeError:
        idx = start + 1
        continue
    if isinstance(obj, dict) and obj.get("weights_id"):
        last = obj["weights_id"]
    idx = end
if not last:
    sys.stderr.write("Error: no weights_id found in peen output\\n")
    sys.exit(1)
print(last)
' "\${log_file}"
}`

function resolveWeightRef(
  steps: PipelineStep[],
  step: PipelineStep
): string | undefined {
  if (step.weightsFromStepId) {
    const prior = steps.find((item) => item.id === step.weightsFromStepId)
    if (!prior) return undefined
    return `$${shellVarForStep(prior.id)}`
  }
  if (step.weightsId?.trim()) return step.weightsId.trim()
  return undefined
}

function resolveMember(
  steps: PipelineStep[],
  member: PipelineMemberSource
): EnsembleMemberInput | null {
  if (member.source === 'registry') {
    if (!member.weightsId.trim()) return null
    return {
      model_name: member.modelName,
      weights: member.weightsId.trim(),
      ...(member.memberWeight
        ? { member_weight: Number(member.memberWeight) || 0 }
        : {}),
    }
  }
  const prior = steps.find((item) => item.id === member.stepId)
  if (!prior || !PRODUCING_KINDS.includes(prior.kind)) return null
  return {
    model_name: prior.modelName,
    weights: `$${shellVarForStep(prior.id)}`,
    ...(member.memberWeight
      ? { member_weight: Number(member.memberWeight) || 0 }
      : {}),
  }
}

function splitForStep(step: PipelineStep) {
  return buildTrainingSplitParams({
    strategy: step.data.splitStrategy,
    trainPct: step.data.trainPct,
    valPct: step.data.valPct,
    testPct: step.data.testPct,
    cvFolds: step.data.cvFolds,
    useOriginalFold: step.data.useOriginalFold,
    originalFoldTestValue: step.data.originalFoldTestValue,
    randomState: step.data.splitRandomState,
    batchTraining: false,
  })
}

export function validatePipeline(steps: PipelineStep[]): string | null {
  if (steps.length === 0) return 'Add at least one step before exporting'
  for (const step of steps) {
    const index = steps.indexOf(step)
    if (step.kind === 'fine_tune' || step.kind === 'evaluate' || step.kind === 'tune') {
      const weight = resolveWeightRef(steps, step)
      if (step.kind === 'fine_tune' && !weight) {
        return `Step "${step.label}" needs pretrained weights (prior step or registry id)`
      }
      if (step.kind === 'evaluate' && !weight) {
        return `Step "${step.label}" needs weights (prior step or registry id)`
      }
      if (step.weightsFromStepId) {
        const priorIndex = steps.findIndex((item) => item.id === step.weightsFromStepId)
        if (priorIndex < 0 || priorIndex >= index) {
          return `Step "${step.label}" must reference an earlier producing step`
        }
        if (!PRODUCING_KINDS.includes(steps[priorIndex].kind)) {
          return `Step "${step.label}" weights source must be train, fine-tune, or tune`
        }
      }
    }
    if (step.kind === 'ensemble') {
      if (step.members.length < 2) {
        return `Step "${step.label}" needs at least two ensemble members`
      }
      const resolved = step.members.map((member) => resolveMember(steps, member))
      if (resolved.some((member) => member == null)) {
        return `Step "${step.label}" has unresolved members`
      }
      if (step.ensembleKind === 'deep') {
        const models = new Set(resolved.map((member) => member!.model_name))
        if (models.size !== 1) {
          return `Deep ensemble step "${step.label}" requires one model architecture`
        }
      }
      for (const member of step.members) {
        if (member.source === 'step') {
          const priorIndex = steps.findIndex((item) => item.id === member.stepId)
          if (priorIndex < 0 || priorIndex >= index) {
            return `Ensemble "${step.label}" members must reference earlier steps`
          }
        }
      }
    }
  }
  return null
}

function commandForStep(steps: PipelineStep[], step: PipelineStep): string {
  const split = splitForStep(step)
  const filterRows = step.data.filterRows

  if (step.kind === 'train' || step.kind === 'fine_tune') {
    const weightRef = step.kind === 'fine_tune' ? resolveWeightRef(steps, step) : undefined
    const hyperparameters = buildHyperparametersPayload(
      step.modelName,
      step.kind === 'fine_tune'
        ? {
            ...step.hyperparameters,
            loadPretrained: true,
            pretrainedWeightId: weightRef ?? step.hyperparameters.pretrainedWeightId,
          }
        : step.hyperparameters
    )
    return trainingRequestToPeen(
      buildTrainingRequestForGroup({
        modelName: step.modelName,
        device: step.device,
        hyperparameters,
        split,
        filterRows,
      })
    )
  }

  if (step.kind === 'tune') {
    const trainCmd = trainingRequestToPeen(
      buildTrainingRequestForGroup({
        modelName: step.modelName,
        device: step.device,
        hyperparameters: {},
        split,
        filterRows,
      })
    )
    let cmd = trainCmd.replace(/^peen train\b/, 'peen tune')
    cmd = cmd.replace(/ --hyperparameters-json (?:'[^']*'|\$[A-Za-z0-9_{}]+)/, '')
    cmd += ` --n-trials ${step.nTrials ?? 20} --register-best-weights`
    const weights = resolveWeightRef(steps, step)
    if (weights) {
      cmd += weights.startsWith('$')
        ? ` --pretrained-weights ${weights}`
        : ` --pretrained-weights '${weights.replace(/'/g, `'\\''`)}'`
    }
    return cmd
  }

  if (step.kind === 'evaluate') {
    const weights = resolveWeightRef(steps, step)
    if (!weights) throw new Error(`Missing weights for step ${step.label}`)
    return evaluationRequestToPeen(
      buildBenchmarkRequestForGroup({
        modelName: step.modelName,
        device: step.device,
        weights,
        split,
        filterRows,
      })
    )
  }

  // ensemble
  const members = step.members
    .map((member) => resolveMember(steps, member))
    .filter((member): member is EnsembleMemberInput => member != null)
  return ensembleRequestToPeen(
    buildEnsembleRequestForGroup({
      ensembleName: step.label,
      kind: step.ensembleKind,
      combine: step.combine,
      combineOptions:
        step.combine === 'trimmed_mean'
          ? { trim_count: Number(step.combineOptions.trim_count ?? 1) }
          : {},
      members,
      device: step.device,
      split,
      filterRows,
    })
  )
}

export function exportPipelineShell(steps: PipelineStep[]): string {
  const issue = validatePipeline(steps)
  if (issue) throw new Error(issue)

  const lines: string[] = [
    '#!/usr/bin/env bash',
    '# Generated by PE Hub Pipeline builder. Requires peen on PATH.',
    'set -euo pipefail',
    '',
    EXTRACT_WEIGHTS_FN,
    '',
    'PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-./pipeline_logs}"',
    'mkdir -p "${PIPELINE_LOG_DIR}"',
    '',
  ]

  for (const step of steps) {
    const varName = shellVarForStep(step.id)
    const logFile = `"\${PIPELINE_LOG_DIR}/${step.id}.log"`
    lines.push(`# --- ${step.label} (${step.kind}) ---`)
    const cmd = commandForStep(steps, step)
    if (PRODUCING_KINDS.includes(step.kind)) {
      lines.push(`${cmd} 2>&1 | tee ${logFile}`)
      lines.push(`${varName}="$(extract_weights_id ${logFile})"`)
      lines.push(`echo "Registered weights: \${${varName}}"`)
    } else {
      lines.push(cmd)
    }
    lines.push('')
  }

  return `${lines.join('\n')}\n`
}
