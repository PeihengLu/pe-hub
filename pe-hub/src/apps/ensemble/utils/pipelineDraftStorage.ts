import type { Edge, Node } from '@xyflow/react'
import type { PipelineNodeKind } from '@apps/ensemble/utils/pipelineGraphTypes'

export const PIPELINE_DRAFT_STORAGE_KEY = 'pe-hub.pipeline-draft.v1'

const VALID_NODE_KINDS = new Set<PipelineNodeKind>([
  'model',
  'data',
  'tune',
  'train',
  'fine_tune',
  'ensemble',
  'evaluate',
])

export interface PipelineDraft {
  version: 1
  updatedAt: string
  nodes: Node[]
  edges: Edge[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function isValidNodeKind(value: unknown): value is PipelineNodeKind {
  return typeof value === 'string' && VALID_NODE_KINDS.has(value as PipelineNodeKind)
}

export function sanitizeNodeForDraft(node: Node): Node {
  const rawData = isRecord(node.data) ? { ...node.data } : {}
  delete rawData._foldPorts

  return {
    id: node.id,
    type: node.type,
    position: {
      x: node.position.x,
      y: node.position.y,
    },
    data: rawData,
  }
}

export function sanitizeEdgeForDraft(edge: Edge): Edge {
  const clean: Edge = {
    id: edge.id,
    source: edge.source,
    target: edge.target,
  }
  if (edge.sourceHandle !== undefined) clean.sourceHandle = edge.sourceHandle
  if (edge.targetHandle !== undefined) clean.targetHandle = edge.targetHandle
  if (edge.animated !== undefined) clean.animated = edge.animated
  if (edge.type !== undefined) clean.type = edge.type
  return clean
}

function isValidDraftNode(value: unknown): value is Node {
  if (!isRecord(value)) return false
  if (typeof value.id !== 'string' || value.id.length === 0) return false
  if (!isRecord(value.position)) return false
  if (typeof value.position.x !== 'number' || !Number.isFinite(value.position.x)) return false
  if (typeof value.position.y !== 'number' || !Number.isFinite(value.position.y)) return false
  if (!isRecord(value.data)) return false
  if (!isValidNodeKind(value.data.kind)) return false
  if (value.type !== undefined && value.type !== value.data.kind) return false
  return true
}

function isValidDraftEdge(value: unknown, nodeIds: Set<string>): value is Edge {
  if (!isRecord(value)) return false
  if (typeof value.id !== 'string' || value.id.length === 0) return false
  if (typeof value.source !== 'string' || !nodeIds.has(value.source)) return false
  if (typeof value.target !== 'string' || !nodeIds.has(value.target)) return false
  if (
    value.sourceHandle !== undefined &&
    value.sourceHandle !== null &&
    typeof value.sourceHandle !== 'string'
  ) {
    return false
  }
  if (
    value.targetHandle !== undefined &&
    value.targetHandle !== null &&
    typeof value.targetHandle !== 'string'
  ) {
    return false
  }
  return true
}

export function parsePipelineDraft(raw: string | null): PipelineDraft | null {
  if (!raw) return null
  try {
    const parsed = JSON.parse(raw) as unknown
    if (!isRecord(parsed) || parsed.version !== 1) return null
    if (!Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) return null

    const nodes: Node[] = []
    const nodeIds = new Set<string>()
    for (const item of parsed.nodes) {
      if (!isValidDraftNode(item)) continue
      if (nodeIds.has(item.id)) continue
      const kind = (item.data as { kind: PipelineNodeKind }).kind
      const clean = sanitizeNodeForDraft({ ...item, type: kind })
      nodes.push(clean)
      nodeIds.add(clean.id)
    }

    const edges: Edge[] = []
    const edgeIds = new Set<string>()
    for (const item of parsed.edges) {
      if (!isValidDraftEdge(item, nodeIds)) continue
      if (edgeIds.has(item.id)) continue
      edges.push(sanitizeEdgeForDraft(item))
      edgeIds.add(item.id)
    }

    const updatedAt =
      typeof parsed.updatedAt === 'string' && parsed.updatedAt.length > 0
        ? parsed.updatedAt
        : new Date().toISOString()

    return {
      version: 1,
      updatedAt,
      nodes,
      edges,
    }
  } catch {
    return null
  }
}

export function loadPipelineDraft(): PipelineDraft | null {
  if (typeof localStorage === 'undefined') return null
  try {
    return parsePipelineDraft(localStorage.getItem(PIPELINE_DRAFT_STORAGE_KEY))
  } catch {
    return null
  }
}

export function savePipelineDraft(nodes: Node[], edges: Edge[]): PipelineDraft | null {
  const draft: PipelineDraft = {
    version: 1,
    updatedAt: new Date().toISOString(),
    nodes: nodes.map(sanitizeNodeForDraft),
    edges: edges.map(sanitizeEdgeForDraft),
  }
  if (typeof localStorage === 'undefined') return draft
  try {
    localStorage.setItem(PIPELINE_DRAFT_STORAGE_KEY, JSON.stringify(draft))
    return draft
  } catch {
    return null
  }
}

export function clearPipelineDraft(): void {
  if (typeof localStorage === 'undefined') return
  try {
    localStorage.removeItem(PIPELINE_DRAFT_STORAGE_KEY)
  } catch {
    // Ignore storage errors (e.g., private browsing quota restrictions)
  }
}
