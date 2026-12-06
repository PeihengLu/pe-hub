import { describe, expect, it } from 'vitest'
import type { Edge, Node } from '@xyflow/react'
import {
  connectedModelName,
  connectedTrainOptimizers,
  isValidPipelineConnection,
} from '@apps/ensemble/utils/pipelineConnections'
import { exportPipelineGraphShell } from '@apps/ensemble/utils/pipelineGraphExport'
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

describe('tune model & optimizer resolution', () => {
  it('resolves connected model and only returns optimizers once a train block is connected', () => {
    const modelNode = node('m', 'model')
    ;(modelNode.data as { modelName: string }).modelName = 'oped'
    const tuneNode = node('tune', 'tune')
    const trainNode = node('tr', 'train')
    ;(trainNode.data as { optimizer: string }).optimizer = 'sgd'

    const nodes = [modelNode, tuneNode, trainNode]
    const modelOnlyEdges: Edge[] = [
      { id: 'e1', source: 'm', sourceHandle: 'model', target: 'tune', targetHandle: 'model' },
    ]
    expect(connectedModelName('tune', nodes, modelOnlyEdges)).toBe('oped')
    expect(connectedTrainOptimizers('tune', nodes, modelOnlyEdges)).toEqual([])

    const withTrainEdges: Edge[] = [
      ...modelOnlyEdges,
      { id: 'e2', source: 'tune', sourceHandle: 'hparams', target: 'tr', targetHandle: 'hparams' },
    ]
    expect(connectedTrainOptimizers('tune', nodes, withTrainEdges)).toEqual([
      { nodeId: 'tr', label: 'Train 1', optimizer: 'sgd' },
    ])
  })

  it('exports optimizer and search-space overrides for connected tune → train', () => {
    const modelNode = node('m', 'model')
    const dataNode = node('d', 'data')
    const tuneNode = node('tune', 'tune')
    ;(tuneNode.data as Record<string, unknown>).modelParamOverrides = {
      deepprime: { hidden_size: { enabled: true, choices: [64, 256] } },
    }
    ;(tuneNode.data as Record<string, unknown>).optimizerParamOverrides = {
      sgd: { momentum: { enabled: true, low: 0.5, high: 0.9 } },
      adam: { lr: { enabled: true, low: 1e-4, high: 1e-3, log: true } },
    }
    const trainNode = node('tr', 'train')
    ;(trainNode.data as { optimizer: string }).optimizer = 'sgd'

    const nodes = [modelNode, dataNode, tuneNode, trainNode]
    const edges: Edge[] = [
      { id: 'e1', source: 'm', sourceHandle: 'model', target: 'tune', targetHandle: 'model' },
      { id: 'e2', source: 'd', sourceHandle: 'data', target: 'tune', targetHandle: 'data' },
      { id: 'e3', source: 'm', sourceHandle: 'model', target: 'tr', targetHandle: 'model' },
      { id: 'e4', source: 'd', sourceHandle: 'data', target: 'tr', targetHandle: 'data' },
      { id: 'e5', source: 'tune', sourceHandle: 'hparams', target: 'tr', targetHandle: 'hparams' },
    ]

    const script = exportPipelineGraphShell(nodes, edges)
    expect(script).toContain('--fixed-hyperparameters-json \'{"optimizer":"sgd"}\'')
    expect(script).toContain('--search-space-json')
    expect(script).toContain('"hidden_size":{"enabled":true,"choices":[64,256]}')
    expect(script).toContain('"momentum":{"enabled":true,"low":0.5,"high":0.9}')
    expect(script).not.toContain('"lr":{"enabled":true,"low":0.0001')
  })
})
