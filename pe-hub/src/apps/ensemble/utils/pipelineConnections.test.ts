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

  it('allows the same data block into train and evaluate', () => {
    const nodes = [node('d', 'data'), node('t', 'train'), node('e', 'evaluate')]
    expect(
      isValidPipelineConnection(
        { source: 'd', sourceHandle: 'data', target: 't', targetHandle: 'data' },
        nodes,
        []
      )
    ).toBe(true)
    expect(
      isValidPipelineConnection(
        { source: 'd', sourceHandle: 'data', target: 'e', targetHandle: 'data' },
        nodes,
        []
      )
    ).toBe(true)
  })

  it('allows data → evaluate and optional tune hparams → train', () => {
    const nodes = [node('d', 'data'), node('e', 'evaluate'), node('tune', 'tune'), node('t', 'train')]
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

  it('runs Optuna inside a train block and keeps architecture fixed', () => {
    const modelNode = node('m', 'model')
    const dataNode = node('d', 'data')
    const trainNode = node('tr', 'train')
    const trainData = trainNode.data as {
      tuneEnabled?: boolean
      nTrials?: number
      hyperparameters: { dpHiddenSize: string }
      optimizer: string
    }
    trainData.tuneEnabled = true
    trainData.nTrials = 8
    trainData.optimizer = 'sgd'
    trainData.hyperparameters.dpHiddenSize = '256'

    const script = exportPipelineGraphShell(
      [modelNode, dataNode, trainNode],
      [
        { id: 'e1', source: 'm', sourceHandle: 'model', target: 'tr', targetHandle: 'model' },
        { id: 'e2', source: 'd', sourceHandle: 'data', target: 'tr', targetHandle: 'data' },
      ]
    )
    expect(script).toContain('peen tune')
    expect(script).not.toContain('peen train')
    expect(script).toContain('--n-trials 8')
    expect(script).toContain('--register-best-weights')
    expect(script).toContain('"hidden_size":256')
    expect(script).toContain('"optimizer":"sgd"')
  })

  it('copies train architecture into the fine-tune command', () => {
    const modelNode = node('m', 'model')
    const trainDataNode = node('d', 'data')
    const fineDataNode = node('d2', 'data')
    const trainNode = node('tr', 'train')
    ;(trainNode.data as { hyperparameters: { dpHiddenSize: string; dpNumLayers: string } }).hyperparameters.dpHiddenSize = '256'
    ;(trainNode.data as { hyperparameters: { dpNumLayers: string } }).hyperparameters.dpNumLayers = '3'
    const fineNode = node('ft', 'fine_tune')
    ;(fineNode.data as { hyperparameters: { dpHiddenSize: string } }).hyperparameters.dpHiddenSize = '32'

    const script = exportPipelineGraphShell(
      [modelNode, trainDataNode, fineDataNode, trainNode, fineNode],
      [
        { id: 'e1', source: 'm', sourceHandle: 'model', target: 'tr', targetHandle: 'model' },
        { id: 'e2', source: 'd', sourceHandle: 'data', target: 'tr', targetHandle: 'data' },
        { id: 'e4', source: 'd2', sourceHandle: 'data', target: 'ft', targetHandle: 'data' },
        { id: 'e5', source: 'tr', sourceHandle: 'weights', target: 'ft', targetHandle: 'weights' },
      ]
    )
    expect(script).toContain("--model 'deepprime'")
    const fineTuneCommand = script.split('peen train').at(-1) ?? ''
    expect(fineTuneCommand).toContain('"hidden_size":256')
    expect(fineTuneCommand).toContain('"num_layers":3')
    expect(fineTuneCommand).not.toContain('"hidden_size":32')
  })

  it('evaluates train weights on the shared data split and infers the model', () => {
    const script = exportPipelineGraphShell(
      [node('m', 'model'), node('d', 'data'), node('tr', 'train'), node('ev', 'evaluate')],
      [
        { id: 'e1', source: 'm', sourceHandle: 'model', target: 'tr', targetHandle: 'model' },
        { id: 'e2', source: 'd', sourceHandle: 'data', target: 'tr', targetHandle: 'data' },
        { id: 'e3', source: 'd', sourceHandle: 'data', target: 'ev', targetHandle: 'data' },
        { id: 'e4', source: 'tr', sourceHandle: 'weights', target: 'ev', targetHandle: 'weights' },
      ]
    )
    const evaluateCommand = script.split('peen evaluate').at(-1) ?? ''
    expect(evaluateCommand).toContain("--model 'deepprime'")
    expect(evaluateCommand).toContain('--split-strategy holdout_3')
    expect(evaluateCommand).toContain('--custom-benchmark')
    expect(
      isValidPipelineConnection(
        { source: 'm', sourceHandle: 'model', target: 'ev', targetHandle: 'model' },
        [node('m', 'model'), node('ev', 'evaluate')],
        []
      )
    ).toBe(false)
  })
})
