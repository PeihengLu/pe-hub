import type { Edge, Node } from '@xyflow/react'
import { buildHyperparametersPayload } from '@apps/ensemble/components/TrainingHyperparametersPanel'
import { buildBenchmarkRequestForGroup } from '@apps/ensemble/utils/benchmarkRequest'
import { buildEnsembleRequestForGroup } from '@apps/ensemble/utils/ensembleRequest'
import {
  connectedDataNode,
  connectedTrainOptimizers,
  deepEnsembleArchitectureIssue,
  parseHandle,
} from '@apps/ensemble/utils/pipelineConnections'
import {
  ensembleRequestToPeen,
  evaluationRequestToPeen,
  trainingRequestToPeen,
} from '@apps/ensemble/utils/peenCommand'
import {
  shellVarForPort,
  type PipelineNodeData,
  type PipelineDataState,
} from '@apps/ensemble/utils/pipelineGraphTypes'
import { buildTrainingRequestForGroup, buildTrainingSplitParams } from '@apps/ensemble/utils/trainingRequest'
import { slugifyBenchmarkName } from '@apps/ensemble/utils/benchmarkScript'
import type { EnsembleMemberInput } from '@apps/ensemble/services/api'

export type PipelineRunMode = 'local' | 'cluster'

export interface PipelineExportOptions {
  runName?: string
  mode?: PipelineRunMode
  experimentsDir?: string
  remoteHost?: string
  remoteResultsDir?: string
}

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`
}

export function buildPipelineRsyncCommand(options: {
  runName?: string
  experimentsDir?: string
  remoteHost?: string
  remoteResultsDir?: string
}): string {
  const slug = slugifyBenchmarkName(options.runName || 'pe-hub-pipeline')
  const localBase = options.experimentsDir?.trim().replace(/\/+$/, '') || './experiments'
  const localTarget = `${localBase}/${slug}`
  const host = options.remoteHost?.trim() || 'user@cluster'
  const remoteBase =
    options.remoteResultsDir?.trim().replace(/\/+$/, '') ||
    `$DATA/pe-hub/pipeline_logs/${slug}`

  return `mkdir -p ${shellQuote(localTarget)} && rsync -avz --progress ${shellQuote(`${host}:${remoteBase}/`)} ${shellQuote(`${localTarget}/`)}`
}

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

function dataOf(node: Node | undefined): PipelineNodeData | undefined {
  return node?.data as PipelineNodeData | undefined
}

function splitParams(data: PipelineDataState) {
  return buildTrainingSplitParams({
    strategy: data.splitStrategy,
    trainPct: data.trainPct,
    valPct: data.valPct,
    testPct: data.testPct,
    cvFolds: data.cvFolds,
    useOriginalFold: data.useOriginalFold,
    originalFoldTestValue: data.originalFoldTestValue,
    randomState: data.splitRandomState,
    batchTraining: false,
  })
}

function incoming(
  nodeId: string,
  handle: string,
  edges: Edge[]
): Edge | undefined {
  return edges.find((edge) => edge.target === nodeId && edge.targetHandle === handle)
}

function modelNameFor(
  nodeId: string,
  nodes: Node[],
  edges: Edge[]
): string | undefined {
  const edge = incoming(nodeId, 'model', edges)
  const source = nodes.find((item) => item.id === edge?.source)
  const data = dataOf(source)
  return data?.kind === 'model' ? data.modelName : undefined
}

function topoSort(nodes: Node[], edges: Edge[]): Node[] {
  const indeg = new Map(nodes.map((node) => [node.id, 0]))
  for (const edge of edges) {
    indeg.set(edge.target, (indeg.get(edge.target) ?? 0) + 1)
  }
  const queue = nodes.filter((node) => (indeg.get(node.id) ?? 0) === 0)
  const ordered: Node[] = []
  const adj = new Map<string, string[]>()
  for (const edge of edges) {
    const list = adj.get(edge.source) ?? []
    list.push(edge.target)
    adj.set(edge.source, list)
  }
  while (queue.length > 0) {
    const node = queue.shift()!
    ordered.push(node)
    for (const next of adj.get(node.id) ?? []) {
      const nextDeg = (indeg.get(next) ?? 0) - 1
      indeg.set(next, nextDeg)
      if (nextDeg === 0) {
        const found = nodes.find((item) => item.id === next)
        if (found) queue.push(found)
      }
    }
  }
  if (ordered.length !== nodes.length) {
    throw new Error('Pipeline has a cycle; remove cyclic wires before export')
  }
  return ordered
}

export function validatePipelineGraph(nodes: Node[], edges: Edge[]): string | null {
  if (nodes.length === 0) return 'Add blocks to the canvas before exporting'

  for (const node of nodes) {
    const data = dataOf(node)
    if (!data) continue

    if (data.kind === 'train' || data.kind === 'fine_tune' || data.kind === 'tune') {
      if (!incoming(node.id, 'model', edges)) {
        return `"${data.label}" needs a Model input`
      }
      if (!incoming(node.id, 'data', edges)) {
        return `"${data.label}" needs a Data input`
      }
      const dataNode = connectedDataNode(node.id, nodes, edges)
      if (dataNode && dataNode.mode !== 'train') {
        return `"${data.label}" must use a train-mode Data block`
      }
    }

    if (data.kind === 'fine_tune' && !incoming(node.id, 'weights', edges)) {
      return `"${data.label}" needs a pretrained weights input`
    }

    if (data.kind === 'evaluate') {
      if (!incoming(node.id, 'model', edges)) {
        return `"${data.label}" needs a Model input`
      }
      if (!incoming(node.id, 'data', edges)) {
        return `"${data.label}" needs an eval Data input`
      }
      const dataNode = connectedDataNode(node.id, nodes, edges)
      if (dataNode && dataNode.mode !== 'eval') {
        return `"${data.label}" must use an eval-mode Data block`
      }
      const hasWeights =
        incoming(node.id, 'weights', edges) || incoming(node.id, 'ensemble', edges)
      if (!hasWeights) {
        return `"${data.label}" needs weights or an ensemble input`
      }
    }

    if (data.kind === 'ensemble') {
      const members = edges.filter((edge) => edge.target === node.id)
      if (members.length < 2) {
        return `"${data.label}" needs at least two weight members`
      }
      const deepIssue = deepEnsembleArchitectureIssue(node.id, nodes, edges)
      if (deepIssue) return deepIssue
    }
  }
  return null
}

function weightsVarFromEdge(edge: Edge): string {
  return `$${shellVarForPort(edge.source, edge.sourceHandle || 'weights')}`
}

export function exportPipelineGraphShell(
  nodes: Node[],
  edges: Edge[],
  options: PipelineExportOptions = {}
): string {
  const issue = validatePipelineGraph(nodes, edges)
  if (issue) throw new Error(issue)

  const mode: PipelineRunMode = options.mode ?? 'local'
  const slug = slugifyBenchmarkName(options.runName || 'pe-hub-pipeline')
  const experimentsDir = options.experimentsDir?.trim() || './experiments'
  const defaultLogDir =
    mode === 'local'
      ? `\${EXPERIMENTS_ROOT}/${slug}`
      : `./pipeline_logs/${slug}`

  const ordered = topoSort(nodes, edges)
  const lines: string[] = [
    '#!/usr/bin/env bash',
    '# Generated by PE Hub Pipeline canvas. Requires peen on PATH.',
    ...(mode === 'cluster'
      ? [
          `#SBATCH --job-name=${slug}`,
          '#SBATCH --gpus=1',
          '#SBATCH --time=12:00:00',
        ]
      : []),
    'set -euo pipefail',
    '',
    `export RUN_ID=${shellQuote(slug)}`,
    `export EXPERIMENTS_ROOT=${shellQuote(experimentsDir)}`,
    '',
    EXTRACT_WEIGHTS_FN,
    '',
    `PIPELINE_LOG_DIR="\${PIPELINE_LOG_DIR:-${defaultLogDir}}"`,
    'mkdir -p "${PIPELINE_LOG_DIR}"',
    '',
  ]

  for (const node of ordered) {
    const data = dataOf(node)
    if (!data) continue
    if (data.kind === 'model' || data.kind === 'data') continue

    lines.push(`# --- ${data.label} (${data.kind}) ---`)

    if (data.kind === 'tune') {
      const modelName = modelNameFor(node.id, nodes, edges)!
      const dataNode = connectedDataNode(node.id, nodes, edges)!
      const connectedTrain = connectedTrainOptimizers(node.id, nodes, edges)
      const connectedOptimizer = connectedTrain[0]?.optimizer
      const trainCmd = trainingRequestToPeen(
        buildTrainingRequestForGroup({
          modelName,
          device: data.device,
          hyperparameters: {},
          split: splitParams(dataNode.data),
          filterRows: dataNode.data.filterRows,
        })
      )
      let cmd = trainCmd.replace(/^peen train\b/, 'peen tune')
      cmd = cmd.replace(/ --hyperparameters-json (?:'[^']*'|\$[A-Za-z0-9_{}]+)/, '')
      if (connectedOptimizer && connectedOptimizer !== 'adam') {
        cmd += ` --fixed-hyperparameters-json '${JSON.stringify({ optimizer: connectedOptimizer })}'`
      }
      const mergedOverrides = {
        ...(data.modelParamOverrides?.[modelName] ?? {}),
        ...(connectedOptimizer ? data.optimizerParamOverrides?.[connectedOptimizer] ?? {} : {}),
      }
      if (Object.keys(mergedOverrides).length > 0) {
        cmd += ` --search-space-json '${JSON.stringify(mergedOverrides)}'`
      }
      cmd += ` --n-trials ${data.nTrials}`
      if (data.registerBestWeights) cmd += ' --register-best-weights'
      const logFile = `"\${PIPELINE_LOG_DIR}/${node.id}.log"`
      lines.push(`${cmd} 2>&1 | tee ${logFile}`)
      if (data.registerBestWeights) {
        const varName = shellVarForPort(node.id, 'weights')
        lines.push(`${varName}="$(extract_weights_id ${logFile})"`)
        lines.push(`echo "Tune weights: \${${varName}}"`)
      }
      const hparamsVar = shellVarForPort(node.id, 'hparams')
      lines.push(`${hparamsVar}="${logFile}"  # Optuna study log; train may use written preset`)
      lines.push('')
      continue
    }

    if (data.kind === 'train' || data.kind === 'fine_tune') {
      const modelName = modelNameFor(node.id, nodes, edges)!
      const dataNode = connectedDataNode(node.id, nodes, edges)!
      const hparamsEdge = incoming(node.id, 'hparams', edges)
      if (hparamsEdge) {
        lines.push(`# Uses hparams from ${hparamsEdge.source} (Tune preset / study)`)
      }
      let weightRef: string | undefined
      if (data.kind === 'fine_tune') {
        const weightsEdge = incoming(node.id, 'weights', edges)
        if (weightsEdge) weightRef = weightsVarFromEdge(weightsEdge)
      }
      const baseHyperparameters = buildHyperparametersPayload(
        modelName,
        data.kind === 'fine_tune'
          ? {
              ...data.hyperparameters,
              loadPretrained: true,
              pretrainedWeightId: weightRef ?? data.hyperparameters.pretrainedWeightId,
            }
          : data.hyperparameters
      )
      const hyperparameters =
        data.optimizer && data.optimizer !== 'adam'
          ? { ...baseHyperparameters, optimizer: data.optimizer }
          : baseHyperparameters
      const cmd = trainingRequestToPeen(
        buildTrainingRequestForGroup({
          modelName,
          device: data.device,
          hyperparameters,
          split: splitParams(dataNode.data),
          filterRows: dataNode.data.filterRows,
        })
      )
      const logFile = `"\${PIPELINE_LOG_DIR}/${node.id}.log"`
      lines.push(`${cmd} 2>&1 | tee ${logFile}`)
      // For CV, peen currently registers one weights_id per job; fold ports share that id
      // until multi-fold job export exists. Each port still gets a named variable.
      const ports =
        dataNode.data.splitStrategy === 'cv'
          ? Array.from(
              { length: Math.max(2, Number(dataNode.data.cvFolds) || 5) },
              (_, fold) => `weights_fold_${fold}`
            )
          : ['weights']
      for (const port of ports) {
        const varName = shellVarForPort(node.id, port)
        lines.push(`${varName}="$(extract_weights_id ${logFile})"`)
      }
      lines.push(`echo "Registered weights from ${data.label}"`)
      lines.push('')
      continue
    }

    if (data.kind === 'ensemble') {
      const memberEdges = edges
        .filter((edge) => edge.target === node.id)
        .sort((a, b) => String(a.targetHandle).localeCompare(String(b.targetHandle)))
      const members: EnsembleMemberInput[] = []
      for (const edge of memberEdges) {
        const source = nodes.find((item) => item.id === edge.source)
        const sourceData = dataOf(source)
        let modelName = 'deepprime'
        if (sourceData?.kind === 'train' || sourceData?.kind === 'fine_tune' || sourceData?.kind === 'tune') {
          modelName = modelNameFor(edge.source, nodes, edges) ?? modelName
        }
        members.push({
          model_name: modelName,
          weights: weightsVarFromEdge(edge),
        })
      }
      // Ensemble needs eval-like filters; use first evaluate data on canvas or empty
      const evalData = nodes
        .map((item) => dataOf(item))
        .find((item) => item?.kind === 'data' && item.mode === 'eval')
      const filterRows = evalData && evalData.kind === 'data' ? evalData.data.filterRows : []
      const split =
        evalData && evalData.kind === 'data'
          ? splitParams(evalData.data)
          : splitParams({
              filterRows: [],
              splitStrategy: 'holdout_2',
              trainPct: '0.8',
              valPct: '0.15',
              testPct: '0.2',
              cvFolds: '5',
              useOriginalFold: true,
              originalFoldTestValue: '-1',
              splitRandomState: '42',
            })
      const cmd = ensembleRequestToPeen(
        buildEnsembleRequestForGroup({
          ensembleName: data.label,
          kind: data.ensembleKind,
          combine: data.combine,
          combineOptions: {},
          members,
          device: data.device,
          split,
          filterRows,
        })
      )
      const logFile = `"\${PIPELINE_LOG_DIR}/${node.id}.log"`
      lines.push(`${cmd} 2>&1 | tee ${logFile}`)
      lines.push('')
      continue
    }

    if (data.kind === 'evaluate') {
      const modelName = modelNameFor(node.id, nodes, edges)!
      const dataNode = connectedDataNode(node.id, nodes, edges)!
      const weightsEdge =
        incoming(node.id, 'weights', edges) || incoming(node.id, 'ensemble', edges)
      if (!weightsEdge) throw new Error(`Missing weights for ${data.label}`)
      const handle = parseHandle(weightsEdge.sourceHandle)
      const weights =
        handle?.port === 'ensemble'
          ? `$${shellVarForPort(weightsEdge.source, 'ensemble')}`
          : weightsVarFromEdge(weightsEdge)
      const cmd = evaluationRequestToPeen(
        buildBenchmarkRequestForGroup({
          modelName,
          device: data.device,
          weights,
          split: splitParams(dataNode.data),
          filterRows: dataNode.data.filterRows,
        })
      )
      const logFile = `"\${PIPELINE_LOG_DIR}/${node.id}.log"`
      lines.push(`${cmd} 2>&1 | tee ${logFile}`)
      lines.push('')
    }
  }

  if (mode === 'cluster') {
    const rsyncCmd = buildPipelineRsyncCommand({
      runName: options.runName || slug,
      experimentsDir,
      remoteHost: options.remoteHost,
      remoteResultsDir: options.remoteResultsDir,
    })
    lines.push('# After the cluster job finishes, rsync outputs back to PE Hub from your local machine:')
    lines.push(`# ${rsyncCmd}`)
    lines.push('')
  }

  return `${lines.join('\n')}\n`
}
