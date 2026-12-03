import { describe, expect, it } from 'vitest'
import type { Edge, Node } from '@xyflow/react'
import { isValidPipelineConnection } from '@apps/ensemble/utils/pipelineConnections'
import { createNodeData, weightOutPorts } from '@apps/ensemble/utils/pipelineGraphTypes'

function node(id: string, kind: Parameters<typeof createNodeData>[0]): Node {
  return {
    id,
    type: kind,
    position: { x: 0, y: 0 },
    data: createNodeData(kind, 0),
  }
}

describe('pipelineConnections', () => {
  it('allows model → train and data(train) → train', () => {
    const nodes = [node('m', 'model'), node('d', 'data'), node('t', 'train')]
    const edges: Edge[] = []
    expect(
      isValidPipelineConnection(
        { source: 'm', sourceHandle: 'model', target: 't', targetHandle: 'model' },
        nodes,
        edges
      )
    ).toBe(true)
    expect(
      isValidPipelineConnection(
        { source: 'd', sourceHandle: 'data', target: 't', targetHandle: 'data' },
        nodes,
        edges
      )
    ).toBe(true)
  })

  it('rejects train-mode data → evaluate', () => {
    const nodes = [node('d', 'data'), node('e', 'evaluate')]
    expect(
      isValidPipelineConnection(
        { source: 'd', sourceHandle: 'data', target: 'e', targetHandle: 'data' },
        nodes,
        []
      )
    ).toBe(false)
  })

  it('allows eval data → evaluate and optional tune hparams → train', () => {
    const data = node('d', 'data')
    ;(data.data as { mode: string }).mode = 'eval'
    const nodes = [data, node('e', 'evaluate'), node('tune', 'tune'), node('t', 'train')]
    expect(
      isValidPipelineConnection(
        { source: 'd', sourceHandle: 'data', target: 'e', targetHandle: 'data' },
        nodes,
        []
      )
    ).toBe(true)
    expect(
      isValidPipelineConnection(
        {
          source: 'tune',
          sourceHandle: 'hparams',
          target: 't',
          targetHandle: 'hparams',
        },
        nodes,
        []
      )
    ).toBe(true)
  })

  it('allows mixed-architecture weights into join ensemble members', () => {
    const nodes = [node('tr', 'train'), node('ens', 'ensemble')]
    expect(
      isValidPipelineConnection(
        {
          source: 'tr',
          sourceHandle: 'weights_fold_0',
          target: 'ens',
          targetHandle: 'weights_in_0',
        },
        nodes,
        []
      )
    ).toBe(true)
  })
})

describe('weightOutPorts', () => {
  it('emits labeled fold ports for cv splits', () => {
    const ports = weightOutPorts({
      filterRows: [],
      splitStrategy: 'cv',
      trainPct: '',
      valPct: '',
      testPct: '',
      cvFolds: '5',
      useOriginalFold: false,
      originalFoldTestValue: '-1',
      splitRandomState: '42',
    })
    expect(ports.map((port) => port.label)).toEqual([
      'fold 0',
      'fold 1',
      'fold 2',
      'fold 3',
      'fold 4',
    ])
  })
})
