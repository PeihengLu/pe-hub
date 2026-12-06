import { describe, expect, it } from 'vitest'
import type { Edge, Node } from '@xyflow/react'
import { createNodeData } from '@apps/ensemble/utils/pipelineGraphTypes'
import {
  parsePipelineDraft,
  sanitizeEdgeForDraft,
  sanitizeNodeForDraft,
} from '@apps/ensemble/utils/pipelineDraftStorage'

describe('pipelineDraftStorage', () => {
  it('round-trips valid nodes and edges while stripping transient fields', () => {
    const modelNode: Node = {
      id: 'model_1',
      type: 'model',
      position: { x: 100, y: 120 },
      selected: true,
      dragging: true,
      data: createNodeData('model', 0) as unknown as Record<string, unknown>,
    }
    const trainNode: Node = {
      id: 'train_1',
      type: 'train',
      position: { x: 400, y: 120 },
      data: {
        ...(createNodeData('train', 1) as unknown as Record<string, unknown>),
        _foldPorts: [{ id: 'weights', label: 'weights' }],
      },
    }
    const edge: Edge = {
      id: 'edge_1',
      source: 'model_1',
      sourceHandle: 'model',
      target: 'train_1',
      targetHandle: 'model',
      animated: true,
      selected: true,
    }

    const raw = JSON.stringify({
      version: 1,
      updatedAt: '2026-12-03T16:00:00.000Z',
      nodes: [sanitizeNodeForDraft(modelNode), sanitizeNodeForDraft(trainNode)],
      edges: [sanitizeEdgeForDraft(edge)],
    })

    const parsed = parsePipelineDraft(raw)
    expect(parsed).not.toBeNull()
    expect(parsed?.nodes).toHaveLength(2)
    expect(parsed?.nodes[0].selected).toBeUndefined()
    expect(parsed?.nodes[0].dragging).toBeUndefined()
    expect((parsed?.nodes[1].data as Record<string, unknown>)._foldPorts).toBeUndefined()
    expect(parsed?.edges).toEqual([
      {
        id: 'edge_1',
        source: 'model_1',
        sourceHandle: 'model',
        target: 'train_1',
        targetHandle: 'model',
        animated: true,
      },
    ])
  })

  it('returns null for malformed JSON or unsupported versions', () => {
    expect(parsePipelineDraft(null)).toBeNull()
    expect(parsePipelineDraft('{not-json')).toBeNull()
    expect(parsePipelineDraft(JSON.stringify({ version: 2, nodes: [], edges: [] }))).toBeNull()
  })

  it('drops invalid nodes and edges pointing to missing nodes', () => {
    const raw = JSON.stringify({
      version: 1,
      updatedAt: '2026-12-03T16:00:00.000Z',
      nodes: [
        {
          id: 'model_1',
          type: 'model',
          position: { x: 10, y: 20 },
          data: createNodeData('model', 0),
        },
        {
          id: 'bad_node',
          type: 'unknown_kind',
          position: { x: 10, y: 20 },
          data: { kind: 'unknown_kind', label: 'Bad' },
        },
      ],
      edges: [
        {
          id: 'dangling_edge',
          source: 'model_1',
          target: 'bad_node',
        },
      ],
    })

    const parsed = parsePipelineDraft(raw)
    expect(parsed?.nodes.map((n) => n.id)).toEqual(['model_1'])
    expect(parsed?.edges).toEqual([])
  })
})
