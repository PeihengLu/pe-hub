import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  addEdge,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
  type NodeTypes,
  type OnSelectionChangeParams,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { useQuery } from 'react-query'
import { BookOpen, Download, Trash2 } from 'lucide-react'
import Card from '@components/Card'
import ErrorAlert from '@components/ErrorAlert'
import SelectMenu from '@components/SelectMenu'
import LoadingSpinner from '@components/LoadingSpinner'
import CopyCliButton from '@apps/ensemble/components/CopyCliButton'
import DataBlockModal from '@apps/ensemble/components/pipeline/DataBlockModal'
import { pipelineNodeTypes } from '@apps/ensemble/components/pipeline/PipelineNodes'
import PipelineTutorialPage from '@apps/ensemble/pages/PipelineTutorialPage'
import api from '@apps/ensemble/services/api'
import {
  connectedDataNode,
  isValidPipelineConnection,
} from '@apps/ensemble/utils/pipelineConnections'
import {
  exportPipelineGraphShell,
  validatePipelineGraph,
} from '@apps/ensemble/utils/pipelineGraphExport'
import {
  createNodeData,
  nodeKindLabel,
  weightOutPorts,
  type DataNodeData,
  type PipelineNodeData,
  type PipelineNodeKind,
} from '@apps/ensemble/utils/pipelineGraphTypes'
import {
  COMBINE_METHOD_OPTIONS,
  type CombineMethod,
} from '@apps/ensemble/config/combineMethods'
import type { EnsembleKind } from '@apps/ensemble/services/api'

const PALETTE: PipelineNodeKind[] = [
  'model',
  'data',
  'tune',
  'train',
  'fine_tune',
  'ensemble',
  'evaluate',
]

const nodeTypes = pipelineNodeTypes as unknown as NodeTypes

function newId(kind: PipelineNodeKind): string {
  return `${kind}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`
}

function asPipelineData(data: unknown): PipelineNodeData {
  return data as unknown as PipelineNodeData
}

function withFoldPorts(nodes: Node[], edges: Edge[]): Node[] {
  return nodes.map((node) => {
    const data = asPipelineData(node.data)
    if (data.kind !== 'train' && data.kind !== 'fine_tune') return node
    const dataNode = connectedDataNode(node.id, nodes, edges)
    const ports = weightOutPorts(dataNode?.data)
    return {
      ...node,
      data: {
        ...(node.data as Record<string, unknown>),
        ...data,
        _foldPorts: ports.map((port) => ({ id: port.id, label: port.label })),
      },
    }
  })
}

function PipelineCanvasInner({
  onOpenTutorial,
}: {
  onOpenTutorial: () => void
}) {
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])
  const [error, setError] = useState<string | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [dataModalId, setDataModalId] = useState<string | null>(null)

  const {
    data: models,
    isLoading: modelsLoading,
    isError: modelsError,
  } = useQuery('models', () => api.listModels(), {
    select: (response) => response.data.models,
  })

  const { data: devices } = useQuery('ensemble-devices', () => api.listDevices(), {
    select: (response) => response.data,
  })

  const selectedNode = useMemo(
    () => nodes.find((node) => node.id === selectedId) ?? null,
    [nodes, selectedId]
  )
  const selectedData = selectedNode
    ? asPipelineData(selectedNode.data)
    : undefined

  const dataModalNode = useMemo(() => {
    if (!dataModalId) return null
    const node = nodes.find((item) => item.id === dataModalId)
    if (!node) return null
    const data = asPipelineData(node.data)
    if (data.kind !== 'data') return null
    return { id: node.id, data }
  }, [dataModalId, nodes])

  useEffect(() => {
    setNodes((prev) => {
      const next = withFoldPorts(prev, edges)
      const changed = next.some((node, index) => {
        const before = (prev[index]?.data as { _foldPorts?: unknown })?._foldPorts
        const after = (node.data as { _foldPorts?: unknown })?._foldPorts
        return JSON.stringify(before) !== JSON.stringify(after)
      })
      return changed ? next : prev
    })
  }, [edges, setNodes])

  const onConnect = useCallback(
    (connection: Connection) => {
      if (!isValidPipelineConnection(connection, nodes, edges)) {
        setError('That connection is not allowed for these blocks / ports')
        return
      }
      setError(null)
      setEdges((prev) => addEdge({ ...connection, animated: true }, prev))
    },
    [nodes, edges, setEdges]
  )

  const isValidConnection = useCallback(
    (connection: Connection | Edge) => isValidPipelineConnection(connection, nodes, edges),
    [nodes, edges]
  )

  const addBlock = (kind: PipelineNodeKind) => {
    const id = newId(kind)
    const data = createNodeData(kind, nodes.length) as unknown as Record<string, unknown>
    const offset = nodes.length * 24
    const node: Node = {
      id,
      type: kind,
      position: { x: 80 + offset, y: 80 + offset },
      data,
    }
    setNodes((prev) => withFoldPorts([...prev, node], edges))
    setSelectedId(id)
    if (kind === 'data') setDataModalId(id)
  }

  const updateSelected = (patch: Record<string, unknown>) => {
    if (!selectedId) return
    setNodes((prev) =>
      prev.map((node) => {
        if (node.id !== selectedId) return node
        return {
          ...node,
          data: { ...(node.data as Record<string, unknown>), ...patch },
        }
      })
    )
  }

  const onSelectionChange = useCallback((params: OnSelectionChangeParams) => {
    setSelectedId(params.nodes[0]?.id ?? null)
  }, [])

  const onNodeDoubleClick = useCallback((_event: React.MouseEvent, node: Node) => {
    const data = asPipelineData(node.data)
    if (data.kind === 'data') setDataModalId(node.id)
  }, [])

  const buildScript = () => {
    const issue = validatePipelineGraph(nodes, edges)
    if (issue) {
      setError(issue)
      return ''
    }
    setError(null)
    return exportPipelineGraphShell(nodes, edges)
  }

  const downloadScript = () => {
    const script = buildScript()
    if (!script) return
    const blob = new Blob([script], { type: 'text/x-shellscript' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'pe-hub-pipeline.sh'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  if (modelsLoading) return <LoadingSpinner message="Loading models..." />
  if (modelsError) {
    return (
      <ErrorAlert message="Could not load models from the Ensemble API. Confirm pe-ensemble is running." />
    )
  }

  return (
    <div className="space-y-6">
      <Card title="Experiment pipeline">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <p className="text-ink-muted max-w-3xl">
            Drag functional blocks onto the canvas and wire allowed ports. Model supplies
            architecture; Data defines datasets (double-click to edit); Tune is an optional
            hparams source for Train / Fine-tune. Train and Fine-tune expose one weights port
            per fold when the connected Data uses cross-validation. Ensemble merges members;
            Evaluate takes model + eval data + weights.
          </p>
          <button
            type="button"
            onClick={onOpenTutorial}
            className="inline-flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-sm font-medium text-ink-muted hover:bg-canvas shrink-0"
          >
            <BookOpen className="w-4 h-4" />
            Block tutorial
          </button>
        </div>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-[14rem_minmax(0,1fr)_18rem] gap-4">
        <Card title="Blocks">
          <div className="space-y-2">
            {PALETTE.map((kind) => (
              <button
                key={kind}
                type="button"
                onClick={() => addBlock(kind)}
                className="w-full rounded-lg border border-line px-3 py-2 text-left text-sm font-medium text-ink-muted hover:bg-canvas"
              >
                {nodeKindLabel(kind)}
              </button>
            ))}
          </div>
        </Card>

        <div className="h-[34rem] rounded-xl border border-line bg-canvas overflow-hidden">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            isValidConnection={isValidConnection}
            onSelectionChange={onSelectionChange}
            onNodeDoubleClick={onNodeDoubleClick}
            nodeTypes={nodeTypes}
            fitView
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={18} color="#d4c4b0" />
            <Controls />
            <MiniMap
              pannable
              zoomable
              className="!bg-surface !border-line"
              maskColor="rgb(42 26 28 / 0.12)"
            />
          </ReactFlow>
        </div>

        <Card title="Inspector">
          {!selectedData ? (
            <p className="text-sm text-ink-faint">Select a block to edit its settings.</p>
          ) : (
            <div className="space-y-3">
              <div>
                <label className="block text-sm font-medium text-ink-muted mb-1">Label</label>
                <input
                  value={selectedData.label}
                  onChange={(event) => updateSelected({ label: event.target.value })}
                  className="w-full px-3 py-2 border border-line-strong rounded-lg text-sm"
                />
              </div>

              {selectedData.kind === 'model' && (
                <div>
                  <label className="block text-sm font-medium text-ink-muted mb-1">
                    Architecture
                  </label>
                  <SelectMenu
                    value={selectedData.modelName}
                    onChange={(value) => updateSelected({ modelName: value })}
                    aria-label="Model architecture"
                    options={
                      models?.map((model) => ({
                        value: model.name,
                        label: model.name,
                      })) ?? []
                    }
                  />
                </div>
              )}

              {selectedData.kind === 'data' && (
                <button
                  type="button"
                  className="w-full rounded-lg border border-line px-3 py-2 text-sm text-ink-muted hover:bg-canvas"
                  onClick={() => setDataModalId(selectedId)}
                >
                  Edit dataset…
                </button>
              )}

              {(selectedData.kind === 'train' ||
                selectedData.kind === 'fine_tune' ||
                selectedData.kind === 'tune' ||
                selectedData.kind === 'ensemble' ||
                selectedData.kind === 'evaluate') && (
                <div>
                  <label className="block text-sm font-medium text-ink-muted mb-1">Device</label>
                  <SelectMenu
                    value={selectedData.device}
                    onChange={(value) => updateSelected({ device: value })}
                    aria-label="Device"
                    options={[
                      {
                        value: 'auto',
                        label: `auto (${devices?.default ?? 'best available'})`,
                      },
                      ...(devices?.devices.map((item) => ({
                        value: item.device_id,
                        label: item.device_id,
                      })) ?? []),
                    ]}
                  />
                </div>
              )}

              {selectedData.kind === 'tune' && (
                <>
                  <div>
                    <label className="block text-sm font-medium text-ink-muted mb-1">
                      Optuna trials
                    </label>
                    <input
                      type="number"
                      min={1}
                      value={selectedData.nTrials}
                      onChange={(event) =>
                        updateSelected({
                          nTrials: Number(event.target.value) || 20,
                        })
                      }
                      className="w-full px-3 py-2 border border-line-strong rounded-lg text-sm"
                    />
                  </div>
                  <label className="flex items-center gap-2 text-sm text-ink-muted">
                    <input
                      type="checkbox"
                      checked={selectedData.registerBestWeights}
                      onChange={(event) =>
                        updateSelected({
                          registerBestWeights: event.target.checked,
                        })
                      }
                    />
                    Register best weights out
                  </label>
                </>
              )}

              {selectedData.kind === 'ensemble' && (
                <>
                  <div>
                    <label className="block text-sm font-medium text-ink-muted mb-1">
                      Ensemble type
                    </label>
                    <SelectMenu
                      value={selectedData.ensembleKind}
                      onChange={(value) =>
                        updateSelected({ ensembleKind: value as EnsembleKind })
                      }
                      aria-label="Ensemble type"
                      options={[
                        { value: 'join', label: 'Join (mixed architectures OK)' },
                        { value: 'deep', label: 'Deep (same architecture)' },
                      ]}
                    />
                  </div>
                  {selectedData.ensembleKind === 'join' && (
                    <div>
                      <label className="block text-sm font-medium text-ink-muted mb-1">
                        Combine
                      </label>
                      <SelectMenu
                        value={selectedData.combine}
                        onChange={(value) =>
                          updateSelected({ combine: value as CombineMethod })
                        }
                        aria-label="Combine method"
                        options={COMBINE_METHOD_OPTIONS.map((item) => ({
                          value: item.id,
                          label: item.label,
                        }))}
                      />
                    </div>
                  )}
                  <div>
                    <label className="block text-sm font-medium text-ink-muted mb-1">
                      Member slots
                    </label>
                    <input
                      type="number"
                      min={2}
                      max={12}
                      value={selectedData.memberSlots}
                      onChange={(event) =>
                        updateSelected({
                          memberSlots: Math.max(2, Number(event.target.value) || 2),
                        })
                      }
                      className="w-full px-3 py-2 border border-line-strong rounded-lg text-sm"
                    />
                  </div>
                </>
              )}

              <button
                type="button"
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-700 hover:bg-red-100"
                onClick={() => {
                  if (!selectedId) return
                  setNodes((prev) => prev.filter((node) => node.id !== selectedId))
                  setEdges((prev) =>
                    prev.filter(
                      (edge) => edge.source !== selectedId && edge.target !== selectedId
                    )
                  )
                  setSelectedId(null)
                }}
              >
                <Trash2 className="w-4 h-4" />
                Delete block
              </button>
            </div>
          )}
        </Card>
      </div>

      <Card title="Export">
        <div className="flex flex-col sm:flex-row gap-2">
          <CopyCliButton
            label="Copy script"
            disabled={nodes.length === 0}
            getText={() => buildScript()}
          />
          <button
            type="button"
            disabled={nodes.length === 0}
            onClick={downloadScript}
            className="w-full border border-line hover:bg-surface-raised disabled:opacity-50 text-ink font-semibold py-2 px-4 rounded-lg flex items-center justify-center gap-2"
          >
            <Download className="w-4 h-4" />
            Download .sh
          </button>
        </div>
        {error && (
          <div className="mt-4">
            <ErrorAlert message={error} onDismiss={() => setError(null)} />
          </div>
        )}
      </Card>

      {dataModalNode && (
        <DataBlockModal
          open
          nodeId={dataModalNode.id}
          value={dataModalNode.data}
          onClose={() => setDataModalId(null)}
          onSave={(nodeId, next: DataNodeData) => {
            setNodes((prev) =>
              withFoldPorts(
                prev.map((node) =>
                  node.id === nodeId
                    ? {
                        ...node,
                        data: next as unknown as Record<string, unknown>,
                      }
                    : node
                ),
                edges
              )
            )
          }}
        />
      )}
    </div>
  )
}

export default function PipelinePage() {
  const [showTutorial, setShowTutorial] = useState(false)

  if (showTutorial) {
    return <PipelineTutorialPage onBack={() => setShowTutorial(false)} />
  }

  return (
    <ReactFlowProvider>
      <PipelineCanvasInner onOpenTutorial={() => setShowTutorial(true)} />
    </ReactFlowProvider>
  )
}
