import type { Connection, Edge, Node } from '@xyflow/react'
import {
  weightOutPorts,
  type DataNodeData,
  type EnsembleNodeData,
  type PipelineNodeData,
  type PipelinePortKind,
} from '@apps/ensemble/utils/pipelineGraphTypes'

export function parseHandle(
  handleId: string | null | undefined
): { port: PipelinePortKind; slot?: number; fold?: number } | null {
  if (!handleId) return null
  if (handleId === 'model' || handleId === 'data' || handleId === 'hparams' || handleId === 'ensemble') {
    return { port: handleId }
  }
  if (handleId === 'weights') return { port: 'weights' }
  const fold = /^weights_fold_(\d+)$/.exec(handleId)
  if (fold) return { port: 'weights', fold: Number(fold[1]) }
  const member = /^weights_in_(\d+)$/.exec(handleId)
  if (member) return { port: 'weights', slot: Number(member[1]) }
  if (handleId === 'weights_in') return { port: 'weights' }
  return null
}

function nodeData(node: Node | undefined): PipelineNodeData | undefined {
  return node?.data as PipelineNodeData | undefined
}

/** Resolve train/eval data node attached to a train-like node. */
export function connectedDataNode(
  nodeId: string,
  nodes: Node[],
  edges: Edge[]
): DataNodeData | undefined {
  const edge = edges.find((item) => item.target === nodeId && item.targetHandle === 'data')
  if (!edge) return undefined
  const source = nodes.find((item) => item.id === edge.source)
  const data = nodeData(source)
  return data?.kind === 'data' ? data : undefined
}

/** Resolve the Model architecture connected to a node's ``model`` input port. */
export function connectedModelName(
  nodeId: string,
  nodes: Node[],
  edges: Edge[]
): string | undefined {
  const edge = edges.find((item) => item.target === nodeId && item.targetHandle === 'model')
  if (!edge) return undefined
  const source = nodes.find((item) => item.id === edge.source)
  const data = nodeData(source)
  return data?.kind === 'model' ? data.modelName : undefined
}

/** Resolve downstream Train / Fine-tune blocks connected to a Tune block's ``hparams`` output. */
export function connectedTrainOptimizers(
  tuneNodeId: string,
  nodes: Node[],
  edges: Edge[]
): Array<{ nodeId: string; label: string; optimizer: string }> {
  const result: Array<{ nodeId: string; label: string; optimizer: string }> = []
  for (const edge of edges) {
    if (edge.source !== tuneNodeId) continue
    if (edge.sourceHandle !== 'hparams' && edge.targetHandle !== 'hparams') continue
    const target = nodes.find((item) => item.id === edge.target)
    const data = nodeData(target)
    if (!target || !data || (data.kind !== 'train' && data.kind !== 'fine_tune')) continue
    result.push({
      nodeId: target.id,
      label: data.label,
      optimizer: data.optimizer || 'adam',
    })
  }
  return result
}

export function expectedWeightHandles(
  nodeId: string,
  nodes: Node[],
  edges: Edge[]
): string[] {
  const data = connectedDataNode(nodeId, nodes, edges)
  return weightOutPorts(data?.data).map((port) => port.id)
}

/**
 * Connection rules:
 * - model → train | fine_tune | tune | evaluate (target handle model)
 * - data(train) → train | fine_tune | tune
 * - data(eval) → evaluate
 * - hparams → train | fine_tune (optional)
 * - weights → fine_tune | evaluate | ensemble member slots
 * - ensemble → evaluate (target weights_in or ensemble)
 */
export function isValidPipelineConnection(
  connection: Connection | Edge,
  nodes: Node[],
  edges: Edge[]
): boolean {
  const source = nodes.find((item) => item.id === connection.source)
  const target = nodes.find((item) => item.id === connection.target)
  if (!source || !target || source.id === target.id) return false

  const sourceData = nodeData(source)
  const targetData = nodeData(target)
  if (!sourceData || !targetData) return false

  const sourceHandle = parseHandle(connection.sourceHandle)
  const targetHandle = parseHandle(connection.targetHandle)
  if (!sourceHandle || !targetHandle) return false
  if (sourceHandle.port !== targetHandle.port && !(sourceHandle.port === 'ensemble' && targetHandle.port === 'weights')) {
    // ensemble out may feed evaluate's weights/ensemble in
    if (!(sourceHandle.port === 'ensemble' && (targetHandle.port === 'weights' || targetHandle.port === 'ensemble'))) {
      return false
    }
  }

  // One edge per target handle (except we allow replacing by xyflow)
  const occupied = edges.some(
    (edge) =>
      edge.target === connection.target &&
      edge.targetHandle === connection.targetHandle &&
      !(edge.source === connection.source && edge.sourceHandle === connection.sourceHandle)
  )
  if (occupied) return false

  switch (sourceData.kind) {
    case 'model':
      if (sourceHandle.port !== 'model') return false
      return (
        targetHandle.port === 'model' &&
        (targetData.kind === 'train' ||
          targetData.kind === 'fine_tune' ||
          targetData.kind === 'tune' ||
          targetData.kind === 'evaluate')
      )
    case 'data':
      if (sourceHandle.port !== 'data') return false
      if (targetHandle.port !== 'data') return false
      if (sourceData.mode === 'eval') {
        return targetData.kind === 'evaluate'
      }
      return (
        targetData.kind === 'train' ||
        targetData.kind === 'fine_tune' ||
        targetData.kind === 'tune'
      )
    case 'tune':
      if (sourceHandle.port === 'hparams') {
        return (
          targetHandle.port === 'hparams' &&
          (targetData.kind === 'train' || targetData.kind === 'fine_tune')
        )
      }
      if (sourceHandle.port === 'weights') {
        return (
          (targetData.kind === 'fine_tune' && targetHandle.port === 'weights') ||
          (targetData.kind === 'evaluate' &&
            (targetHandle.port === 'weights' || targetHandle.port === 'ensemble')) ||
          (targetData.kind === 'ensemble' && targetHandle.port === 'weights')
        )
      }
      return false
    case 'train':
    case 'fine_tune':
      if (sourceHandle.port !== 'weights') return false
      return (
        (targetData.kind === 'fine_tune' && targetHandle.port === 'weights') ||
        (targetData.kind === 'evaluate' &&
          (targetHandle.port === 'weights' || targetHandle.port === 'ensemble')) ||
        (targetData.kind === 'ensemble' && targetHandle.port === 'weights')
      )
    case 'ensemble':
      if (sourceHandle.port !== 'ensemble') return false
      return (
        targetData.kind === 'evaluate' &&
        (targetHandle.port === 'weights' || targetHandle.port === 'ensemble')
      )
    default:
      return false
  }
}

/** Deep ensemble: all incoming weight sources must share one model architecture. */
export function deepEnsembleArchitectureIssue(
  ensembleNodeId: string,
  nodes: Node[],
  edges: Edge[]
): string | null {
  const ensemble = nodes.find((item) => item.id === ensembleNodeId)
  const data = nodeData(ensemble)
  if (!data || data.kind !== 'ensemble' || data.ensembleKind !== 'deep') return null

  const models = new Set<string>()
  for (const edge of edges.filter((item) => item.target === ensembleNodeId)) {
    const source = nodes.find((item) => item.id === edge.source)
    const sourceData = nodeData(source)
    if (!sourceData) continue
    if (sourceData.kind === 'model') models.add(sourceData.modelName)
    else {
      // Walk back to model via train/fine_tune/tune
      const modelEdge = edges.find(
        (item) => item.target === edge.source && item.targetHandle === 'model'
      )
      const modelNode = nodes.find((item) => item.id === modelEdge?.source)
      const modelData = nodeData(modelNode)
      if (modelData?.kind === 'model') models.add(modelData.modelName)
    }
  }
  if (models.size > 1) {
    return 'Deep ensemble requires one architecture for all members'
  }
  return null
}

export function ensembleMemberCount(data: EnsembleNodeData): number {
  return Math.max(2, data.memberSlots)
}
