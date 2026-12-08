import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  BackgroundVariant,
  ControlButton,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  addEdge,
  useEdgesState,
  useNodesState,
  useReactFlow,
  useStore,
  useStoreApi,
  type Connection,
  type Edge,
  type Node,
  type NodeTypes,
  type OnSelectionChangeParams,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { useQuery } from 'react-query'
import { BookOpen, Check, Download, FolderOpen, RotateCcw, Settings, Trash2 } from 'lucide-react'
import Card from '@components/Card'
import ErrorAlert from '@components/ErrorAlert'
import SelectMenu from '@components/SelectMenu'
import LoadingSpinner from '@components/LoadingSpinner'
import { useDesktopContext } from '@components/DesktopSetupGate'
import { openExperimentsDir } from '@config/desktop'
import CopyCliButton from '@apps/ensemble/components/CopyCliButton'
import LocalRunPanel from '@apps/ensemble/components/LocalRunPanel'
import DataBlockModal from '@apps/ensemble/components/pipeline/DataBlockModal'
import { pipelineNodeTypes } from '@apps/ensemble/components/pipeline/PipelineNodes'
import TunableParamsEditor from '@apps/ensemble/components/pipeline/TunableParamsEditor'
import PipelineTutorialPage from '@apps/ensemble/pages/PipelineTutorialPage'
import api from '@apps/ensemble/services/api'
import {
  connectedDataNode,
  connectedModelName,
  connectedTrainOptimizers,
  isValidPipelineConnection,
  modelNameForNode,
  parseHandle,
  upstreamTrainNode,
} from '@apps/ensemble/utils/pipelineConnections'
import {
  clearPipelineDraft,
  loadPipelineDraft,
  savePipelineDraft,
} from '@apps/ensemble/utils/pipelineDraftStorage'
import {
  buildPipelineRsyncCommand,
  exportPipelineGraphShell,
  validatePipelineGraph,
  type PipelineRunMode,
} from '@apps/ensemble/utils/pipelineGraphExport'
import { slugifyBenchmarkName } from '@apps/ensemble/utils/benchmarkScript'
import {
  createNodeData,
  nextBlockIndex,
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
  'train',
  'fine_tune',
  'ensemble',
  'evaluate',
]

const nodeTypes = pipelineNodeTypes as unknown as NodeTypes

const PIPELINE_GRID_SIZE = 20
const PIPELINE_SNAP_GRID: [number, number] = [PIPELINE_GRID_SIZE, PIPELINE_GRID_SIZE]
const PIPELINE_SNAP_STORAGE_KEY = 'pe-hub.pipeline-snap.v1'

function readPipelineSnapEnabled(): boolean {
  if (typeof localStorage === 'undefined') return false
  try {
    return localStorage.getItem(PIPELINE_SNAP_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

function alignNodesToGrid(nodes: Node[]): Node[] {
  let changed = false
  const next = nodes.map((node) => {
    const x = PIPELINE_GRID_SIZE * Math.round(node.position.x / PIPELINE_GRID_SIZE)
    const y = PIPELINE_GRID_SIZE * Math.round(node.position.y / PIPELINE_GRID_SIZE)
    if (x === node.position.x && y === node.position.y) return node
    changed = true
    return { ...node, position: { x, y } }
  })
  return changed ? next : nodes
}

function PlusIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" aria-hidden>
      <path d="M32 18.133H18.133V32h-4.266V18.133H0v-4.266h13.867V0h4.266v13.867H32z" />
    </svg>
  )
}

function MinusIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 5" aria-hidden>
      <path d="M0 0h32v4.2H0z" />
    </svg>
  )
}

function FullScreenIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 30" aria-hidden>
      <path d="M3.692 4.63c0-.53.4-.938.939-.938h5.215V0H4.708C2.13 0 0 2.054 0 4.63v5.216h3.692V4.631zM27.354 0h-5.2v3.692h5.17c.53 0 .984.4.984.939v5.215H32V4.631A4.624 4.624 0 0027.354 0zm.954 24.83c0 .532-.4.94-.939.94h-5.215v3.768h5.215c2.577 0 4.631-2.13 4.631-4.707v-5.139h-3.692v5.139zm-23.677.94c-.531 0-.939-.4-.939-.94v-5.138H0v5.139c0 2.577 2.13 4.707 4.708 4.707h5.138V25.77H4.631z" />
    </svg>
  )
}

function GridSnapIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" aria-hidden>
      <path d="M0 0h14v14H0zm18 0h14v14H18zM0 18h14v14H0zm18 0h14v14H18z" />
    </svg>
  )
}

function LockIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 25 32" aria-hidden>
      <path d="M21.333 10.667H19.81V7.619C19.81 3.429 16.38 0 12.19 0 8 0 4.571 3.429 4.571 7.619v3.048H3.048A3.056 3.056 0 000 13.714v15.238A3.056 3.056 0 003.048 32h18.285a3.056 3.056 0 003.048-3.048V13.714a3.056 3.056 0 00-3.048-3.047zM12.19 24.533a3.056 3.056 0 01-3.047-3.047 3.056 3.056 0 013.047-3.048 3.056 3.056 0 013.048 3.048 3.056 3.056 0 01-3.048 3.047zm4.724-13.866H7.467V7.619c0-2.59 2.133-4.724 4.723-4.724 2.591 0 4.724 2.133 4.724 4.724v3.048z" />
    </svg>
  )
}

function UnlockIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 25 32" aria-hidden>
      <path d="M21.333 10.667H19.81V7.619C19.81 3.429 16.38 0 12.19 0c-4.114 1.828-1.37 2.133.305 2.438 1.676.305 4.42 2.59 4.42 5.181v3.048H3.047A3.056 3.056 0 000 13.714v15.238A3.056 3.056 0 003.048 32h18.285a3.056 3.056 0 003.048-3.048V13.714a3.056 3.056 0 00-3.048-3.047zM12.19 24.533a3.056 3.056 0 01-3.047-3.047 3.056 3.056 0 013.047-3.048 3.056 3.056 0 013.048 3.048 3.056 3.056 0 01-3.048 3.047z" />
    </svg>
  )
}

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
  const initialDraft = useMemo(() => loadPipelineDraft(), [])
  const initialNodes = useMemo(
    () => (initialDraft ? withFoldPorts(initialDraft.nodes, initialDraft.edges) : []),
    [initialDraft]
  )
  const initialEdges = useMemo(() => initialDraft?.edges ?? [], [initialDraft])

  const [nodes, setNodes, onNodesChange] = useNodesState<Node>(initialNodes)
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initialEdges)
  const [draftSavedAt, setDraftSavedAt] = useState<string | null>(
    () => initialDraft?.updatedAt ?? null
  )
  const { isDesktop, status: desktopStatus, openSettings } = useDesktopContext()
  const [error, setError] = useState<string | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [dataModalId, setDataModalId] = useState<string | null>(null)
  const [snapToGrid, setSnapToGrid] = useState(readPipelineSnapEnabled)
  const [runName, setRunName] = useState('pe-hub-pipeline')
  const [runMode, setRunMode] = useState<PipelineRunMode>('local')
  const [manualExperimentsDir, setManualExperimentsDir] = useState('./experiments')
  const [remoteHost, setRemoteHost] = useState('user@htc-login.arc.ox.ac.uk')
  const [remoteResultsDir, setRemoteResultsDir] = useState('')
  const skipInitialSaveRef = useRef(true)

  const experimentsDir = isDesktop
    ? desktopStatus?.experimentsDir || manualExperimentsDir
    : manualExperimentsDir

  useEffect(() => {
    if (typeof localStorage === 'undefined') return
    try {
      localStorage.setItem(PIPELINE_SNAP_STORAGE_KEY, snapToGrid ? '1' : '0')
    } catch {
      // Ignore storage errors (private browsing, quota).
    }
  }, [snapToGrid])

  const toggleSnapToGrid = () => {
    const next = !snapToGrid
    setSnapToGrid(next)
    if (next) setNodes((current) => alignNodesToGrid(current))
  }

  const { zoomIn, zoomOut, fitView } = useReactFlow()
  const store = useStoreApi()
  const isInteractive = useStore(
    (state) => state.nodesDraggable || state.nodesConnectable || state.elementsSelectable
  )
  const maxZoomReached = useStore((state) => state.transform[2] >= state.maxZoom)
  const minZoomReached = useStore((state) => state.transform[2] <= state.minZoom)
  const toggleInteractive = () => {
    const next = !isInteractive
    store.setState({
      nodesDraggable: next,
      nodesConnectable: next,
      elementsSelectable: next,
    })
  }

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

  const { data: optimizers } = useQuery('ensemble-optimizers', () => api.listOptimizers(), {
    select: (response) => response.data.optimizers,
  })

  const selectedNode = useMemo(
    () => nodes.find((node) => node.id === selectedId) ?? null,
    [nodes, selectedId]
  )
  const selectedData = selectedNode
    ? asPipelineData(selectedNode.data)
    : undefined

  const selectedTuneModel = useMemo(() => {
    if (!selectedNode || (selectedData?.kind !== 'tune' && selectedData?.kind !== 'train')) {
      return undefined
    }
    return connectedModelName(selectedNode.id, nodes, edges)
  }, [selectedNode, selectedData?.kind, nodes, edges])

  const selectedTuneTrainTargets = useMemo(() => {
    if (!selectedNode || selectedData?.kind !== 'tune') return []
    return connectedTrainOptimizers(selectedNode.id, nodes, edges)
  }, [selectedNode, selectedData?.kind, nodes, edges])

  const selectedUpstreamTrain = useMemo(() => {
    if (!selectedNode || selectedData?.kind !== 'fine_tune') return undefined
    return upstreamTrainNode(selectedNode.id, nodes, edges)
  }, [selectedNode, selectedData?.kind, nodes, edges])

  const selectedFineTuneModel = useMemo(() => {
    if (!selectedNode || selectedData?.kind !== 'fine_tune') return undefined
    return modelNameForNode(selectedNode.id, nodes, edges)
  }, [selectedNode, selectedData?.kind, nodes, edges])

  const selectedEvaluateNote = useMemo(() => {
    if (!selectedNode || selectedData?.kind !== 'evaluate') return undefined
    const scoreEdge = edges.find(
      (edge) =>
        edge.target === selectedNode.id &&
        (edge.targetHandle === 'weights' || edge.targetHandle === 'ensemble')
    )
    if (!scoreEdge) {
      return 'Wire weights or an ensemble, plus a data block. Evaluate scores the test side of that split.'
    }
    if (parseHandle(scoreEdge.sourceHandle)?.port === 'ensemble' || scoreEdge.targetHandle === 'ensemble') {
      const source = nodes.find((item) => item.id === scoreEdge.source)
      const sourceData = source?.data as { label?: string } | undefined
      return `Scores ${sourceData?.label ?? 'the ensemble'} on the test side of the connected split.`
    }
    const modelName = modelNameForNode(scoreEdge.source, nodes, edges)
    return modelName
      ? `Model ${modelName} comes from the weights. This block scores the test side of the connected split.`
      : 'Wire weights that come from a Train block. This block scores the test side of the connected split.'
  }, [selectedNode, selectedData?.kind, nodes, edges])

  const selectedTuneOptimizer =
    selectedData?.kind === 'train'
      ? selectedData.optimizer || 'adam'
      : selectedTuneTrainTargets[0]?.optimizer

  const {
    data: tunableParams,
    isLoading: tunableParamsLoading,
    isError: tunableParamsError,
  } = useQuery(
    ['tune-parameters', selectedTuneModel ?? null, selectedTuneOptimizer ?? null],
    () =>
      api.getTunableParameters({
        model: selectedTuneModel,
        optimizer: selectedTuneOptimizer,
      }),
    {
      enabled:
        ((selectedData?.kind === 'train' && Boolean(selectedData.tuneEnabled)) ||
          selectedData?.kind === 'tune') &&
        Boolean(selectedTuneModel || selectedTuneOptimizer),
      select: (response) => response.data,
    }
  )

  const optimizerOptions = useMemo(() => {
    if (optimizers && optimizers.length > 0) {
      return optimizers.map((item) => ({
        value: item.name,
        label: item.display_name,
      }))
    }
    return [
      { value: 'adam', label: 'Adam' },
      { value: 'adamw', label: 'AdamW' },
      { value: 'sgd', label: 'SGD' },
      { value: 'rmsprop', label: 'RMSprop' },
    ]
  }, [optimizers])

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

  useEffect(() => {
    if (skipInitialSaveRef.current) {
      skipInitialSaveRef.current = false
      return
    }
    if (nodes.length === 0 && edges.length === 0) {
      clearPipelineDraft()
      setDraftSavedAt(null)
      return
    }
    const saved = savePipelineDraft(nodes, edges)
    setDraftSavedAt(saved?.updatedAt ?? null)
  }, [nodes, edges])

  const clearDraft = () => {
    setNodes([])
    setEdges([])
    setSelectedId(null)
    setDataModalId(null)
    setError(null)
    clearPipelineDraft()
    setDraftSavedAt(null)
  }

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
    const existingLabels = nodes
      .filter((node) => asPipelineData(node.data).kind === kind)
      .map((node) => asPipelineData(node.data).label)
    const data = createNodeData(kind, nextBlockIndex(kind, existingLabels)) as unknown as Record<
      string,
      unknown
    >
    const step = snapToGrid ? PIPELINE_GRID_SIZE : 24
    const offset = nodes.length * step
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
    return exportPipelineGraphShell(nodes, edges, {
      runName,
      mode: runMode,
      experimentsDir,
      remoteHost,
      remoteResultsDir: remoteResultsDir.trim() || undefined,
    })
  }

  const pipelineRsyncCommand = useMemo(
    () =>
      buildPipelineRsyncCommand({
        runName,
        experimentsDir,
        remoteHost,
        remoteResultsDir: remoteResultsDir.trim() || undefined,
      }),
    [runName, experimentsDir, remoteHost, remoteResultsDir]
  )

  const downloadScript = () => {
    const script = buildScript()
    if (!script) return
    const slug = slugifyBenchmarkName(runName || 'pe-hub-pipeline')
    const blob = new Blob([script], { type: 'text/x-shellscript' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `${slug}_${runMode}.sh`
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
            architecture; Data defines datasets (double-click to edit). Train can search
            hyperparameters before it registers weights. Fine-tune takes a pretrained weight
            and data, and infers the model from that weight. Train and Fine-tune expose one
            weights port per fold when the connected Data uses cross-validation. Ensemble
            merges members. Evaluate takes weights or an ensemble plus a data block, and scores
            the test side of that split.
          </p>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {draftSavedAt && nodes.length > 0 && (
              <span
                className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-canvas px-2.5 py-2 text-xs text-ink-faint"
                title={`Last auto-saved ${new Date(draftSavedAt).toLocaleString()}`}
              >
                <Check className="w-3.5 h-3.5" />
                Draft saved
              </span>
            )}
            <button
              type="button"
              disabled={nodes.length === 0 && edges.length === 0}
              onClick={clearDraft}
              className="inline-flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-sm font-medium text-ink-muted hover:bg-canvas disabled:opacity-50"
            >
              <RotateCcw className="w-4 h-4" />
              Clear draft
            </button>
            <button
              type="button"
              onClick={onOpenTutorial}
              className="inline-flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-sm font-medium text-ink-muted hover:bg-canvas"
            >
              <BookOpen className="w-4 h-4" />
              Block tutorial
            </button>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-[14rem_minmax(0,1fr)_20rem] gap-4">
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

        <div className="pipeline-canvas relative h-[34rem] overflow-hidden rounded-xl border border-line bg-canvas xl:h-auto">
          <div className="absolute inset-0">
          <ReactFlow
            className="h-full w-full"
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            isValidConnection={isValidConnection}
            onSelectionChange={onSelectionChange}
            onNodeDoubleClick={onNodeDoubleClick}
            nodeTypes={nodeTypes}
            snapToGrid={snapToGrid}
            snapGrid={PIPELINE_SNAP_GRID}
            fitView
            proOptions={{ hideAttribution: true }}
          >
            <Background
              gap={PIPELINE_GRID_SIZE}
              color={snapToGrid ? '#c4b09a' : '#d4c4b0'}
              variant={snapToGrid ? BackgroundVariant.Lines : BackgroundVariant.Dots}
            />
            <Controls showZoom={false} showFitView={false} showInteractive={false}>
              <ControlButton
                data-label="Zoom in"
                aria-label="Zoom in"
                onClick={() => zoomIn()}
                disabled={maxZoomReached}
              >
                <PlusIcon />
              </ControlButton>
              <ControlButton
                data-label="Zoom out"
                aria-label="Zoom out"
                onClick={() => zoomOut()}
                disabled={minZoomReached}
              >
                <MinusIcon />
              </ControlButton>
              <ControlButton
                data-label="Full screen"
                aria-label="Full screen"
                onClick={() => fitView()}
              >
                <FullScreenIcon />
              </ControlButton>
              <ControlButton
                className="pipeline-snap-control"
                data-label="Snap to grid"
                aria-pressed={snapToGrid}
                aria-label="Snap to grid"
                onClick={toggleSnapToGrid}
                style={
                  snapToGrid
                    ? { background: '#c9a227', color: '#271416' }
                    : undefined
                }
              >
                <GridSnapIcon />
              </ControlButton>
              <ControlButton
                className="react-flow__controls-interactive"
                data-label="Lock grid"
                aria-label="Lock grid"
                onClick={toggleInteractive}
              >
                {isInteractive ? <UnlockIcon /> : <LockIcon />}
              </ControlButton>
            </Controls>
            <MiniMap
              pannable
              zoomable
              className="!bg-surface !border-line"
              maskColor="rgb(42 26 28 / 0.12)"
            />
          </ReactFlow>
          </div>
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

              {(selectedData.kind === 'train' || selectedData.kind === 'fine_tune') && (
                <div>
                  <label className="block text-sm font-medium text-ink-muted mb-1">
                    Optimizer
                  </label>
                  <SelectMenu
                    value={selectedData.optimizer || 'adam'}
                    onChange={(value) => updateSelected({ optimizer: value })}
                    aria-label="Optimizer"
                    options={optimizerOptions}
                  />
                </div>
              )}

              {selectedData.kind === 'evaluate' && selectedEvaluateNote && (
                <p className="text-xs text-ink-faint">{selectedEvaluateNote}</p>
              )}

              {selectedData.kind === 'fine_tune' && (
                <p className="text-xs text-ink-faint">
                  {selectedFineTuneModel
                    ? `Model ${selectedFineTuneModel} comes from the pretrained weight${
                        selectedUpstreamTrain ? ` (${selectedUpstreamTrain.data.label})` : ''
                      }. Learning rate, epochs, and optimizer stay on this block.`
                    : 'Wire a pretrained weight to set the model. Learning rate, epochs, and optimizer stay on this block.'}
                </p>
              )}

              {selectedData.kind === 'train' && (
                <>
                  <label className="flex items-center gap-2 text-sm text-ink-muted">
                    <input
                      type="checkbox"
                      checked={Boolean(selectedData.tuneEnabled)}
                      onChange={(event) =>
                        updateSelected({ tuneEnabled: event.target.checked })
                      }
                    />
                    Tune hyperparameters
                  </label>
                  {selectedData.tuneEnabled && (
                    <>
                      <div>
                        <label className="block text-sm font-medium text-ink-muted mb-1">
                          Optuna trials
                        </label>
                        <input
                          type="number"
                          min={1}
                          value={selectedData.nTrials ?? 20}
                          onChange={(event) =>
                            updateSelected({
                              nTrials: Number(event.target.value) || 20,
                            })
                          }
                          className="w-full px-3 py-2 border border-line-strong rounded-lg text-sm"
                        />
                      </div>
                      <p className="text-xs text-ink-faint">
                        The search uses this block's data. Test rows stay held out, and the
                        weights port is the best trial retrained with this block's architecture.
                      </p>
                      <div className="space-y-2.5 pt-1 border-t border-line max-h-[22rem] overflow-y-auto pr-0.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-ink">Tunable parameters</span>
                          {((selectedTuneModel &&
                            Object.keys(selectedData.modelParamOverrides?.[selectedTuneModel] ?? {})
                              .length > 0) ||
                            Object.keys(
                              selectedData.optimizerParamOverrides?.[selectedTuneOptimizer ?? 'adam'] ??
                                {}
                            ).length > 0) && (
                            <button
                              type="button"
                              onClick={() => {
                                const nextModelOverrides = {
                                  ...(selectedData.modelParamOverrides ?? {}),
                                }
                                const nextOptimizerOverrides = {
                                  ...(selectedData.optimizerParamOverrides ?? {}),
                                }
                                if (selectedTuneModel) delete nextModelOverrides[selectedTuneModel]
                                delete nextOptimizerOverrides[selectedTuneOptimizer ?? 'adam']
                                updateSelected({
                                  modelParamOverrides: nextModelOverrides,
                                  optimizerParamOverrides: nextOptimizerOverrides,
                                })
                              }}
                              className="text-[11px] text-ink-muted hover:text-ink underline"
                            >
                              Reset ranges
                            </button>
                          )}
                        </div>
                        {tunableParamsLoading ? (
                          <p className="text-xs text-ink-faint">Loading tunable parameters…</p>
                        ) : tunableParamsError ? (
                          <p className="text-xs text-red-700">
                            Could not load tunable parameters from pe-ensemble.
                          </p>
                        ) : (
                          <>
                            {!selectedTuneModel ? (
                              <div className="rounded-lg border border-dashed border-line bg-canvas p-2.5 text-xs text-ink-faint">
                                Connect a Model block to view and configure model tunable parameters.
                              </div>
                            ) : (
                              <TunableParamsEditor
                                title={`Model · ${selectedTuneModel}`}
                                specs={tunableParams?.model_parameters ?? []}
                                overrides={
                                  selectedData.modelParamOverrides?.[selectedTuneModel] ?? {}
                                }
                                onChange={(next) =>
                                  updateSelected({
                                    modelParamOverrides: {
                                      ...(selectedData.modelParamOverrides ?? {}),
                                      [selectedTuneModel]: next,
                                    },
                                  })
                                }
                                emptyMessage={`No tunable model parameters exposed for ${selectedTuneModel}.`}
                              />
                            )}
                            <TunableParamsEditor
                              title={`Optimizer · ${
                                optimizerOptions.find((item) => item.value === (selectedTuneOptimizer ?? 'adam'))
                                  ?.label ?? (selectedTuneOptimizer ?? 'adam')
                              }`}
                              specs={tunableParams?.optimizer_parameters ?? []}
                              overrides={
                                selectedData.optimizerParamOverrides?.[selectedTuneOptimizer ?? 'adam'] ??
                                {}
                              }
                              onChange={(next) =>
                                updateSelected({
                                  optimizerParamOverrides: {
                                    ...(selectedData.optimizerParamOverrides ?? {}),
                                    [selectedTuneOptimizer ?? 'adam']: next,
                                  },
                                })
                              }
                              emptyMessage={`No tunable parameters exposed for ${selectedTuneOptimizer ?? 'adam'}.`}
                            />
                          </>
                        )}
                      </div>
                    </>
                  )}
                </>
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

                  <div className="space-y-2.5 pt-1 border-t border-line max-h-[22rem] overflow-y-auto pr-0.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-ink">Tunable parameters</span>
                      {((selectedTuneModel &&
                        Object.keys(selectedData.modelParamOverrides?.[selectedTuneModel] ?? {})
                          .length > 0) ||
                        (selectedTuneOptimizer &&
                          Object.keys(
                            selectedData.optimizerParamOverrides?.[selectedTuneOptimizer] ?? {}
                          ).length > 0)) && (
                        <button
                          type="button"
                          onClick={() => {
                            const nextModelOverrides = {
                              ...(selectedData.modelParamOverrides ?? {}),
                            }
                            const nextOptimizerOverrides = {
                              ...(selectedData.optimizerParamOverrides ?? {}),
                            }
                            if (selectedTuneModel) delete nextModelOverrides[selectedTuneModel]
                            if (selectedTuneOptimizer) {
                              delete nextOptimizerOverrides[selectedTuneOptimizer]
                            }
                            updateSelected({
                              modelParamOverrides: nextModelOverrides,
                              optimizerParamOverrides: nextOptimizerOverrides,
                            })
                          }}
                          className="text-[11px] text-ink-muted hover:text-ink underline"
                        >
                          Reset ranges
                        </button>
                      )}
                    </div>

                    {tunableParamsLoading ? (
                      <p className="text-xs text-ink-faint">Loading tunable parameters…</p>
                    ) : tunableParamsError ? (
                      <p className="text-xs text-red-700">
                        Could not load tunable parameters from pe-ensemble.
                      </p>
                    ) : (
                      <>
                        {!selectedTuneModel ? (
                          <div className="rounded-lg border border-dashed border-line bg-canvas p-2.5 text-xs text-ink-faint">
                            Connect a Model block to view and configure model tunable parameters.
                          </div>
                        ) : (
                          <TunableParamsEditor
                            title={`Model · ${selectedTuneModel}`}
                            specs={tunableParams?.model_parameters ?? []}
                            overrides={selectedData.modelParamOverrides?.[selectedTuneModel] ?? {}}
                            onChange={(next) =>
                              updateSelected({
                                modelParamOverrides: {
                                  ...(selectedData.modelParamOverrides ?? {}),
                                  [selectedTuneModel]: next,
                                },
                              })
                            }
                            emptyMessage={`No tunable model parameters exposed for ${selectedTuneModel}.`}
                          />
                        )}

                        {!selectedTuneOptimizer ? (
                          <div className="rounded-lg border border-dashed border-line bg-canvas p-2.5 text-xs text-ink-faint">
                            Connect a Train or Fine-tune block to configure optimizer tunable
                            parameters.
                          </div>
                        ) : (
                          <>
                            {new Set(selectedTuneTrainTargets.map((item) => item.optimizer)).size >
                              1 && (
                              <p className="text-[11px] text-amber-700">
                                Multiple connected Train blocks use different optimizers; showing{' '}
                                {selectedTuneOptimizer} from {selectedTuneTrainTargets[0].label}.
                              </p>
                            )}
                            <TunableParamsEditor
                              title={`Optimizer · ${
                                optimizerOptions.find((o) => o.value === selectedTuneOptimizer)
                                  ?.label ?? selectedTuneOptimizer
                              }`}
                              subtitle={`From ${selectedTuneTrainTargets[0].label}`}
                              specs={tunableParams?.optimizer_parameters ?? []}
                              overrides={
                                selectedData.optimizerParamOverrides?.[selectedTuneOptimizer] ?? {}
                              }
                              onChange={(next) =>
                                updateSelected({
                                  optimizerParamOverrides: {
                                    ...(selectedData.optimizerParamOverrides ?? {}),
                                    [selectedTuneOptimizer]: next,
                                  },
                                })
                              }
                              emptyMessage={`No tunable parameters exposed for ${selectedTuneOptimizer}.`}
                            />
                          </>
                        )}
                      </>
                    )}
                  </div>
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
        <div className="space-y-4">
          <div className="grid gap-3 md:grid-cols-2">
            <label className="block text-xs text-ink-muted">
              Run name
              <input
                type="text"
                value={runName}
                onChange={(event) => setRunName(event.target.value)}
                placeholder="pe-hub-pipeline"
                className="mt-1 w-full rounded-md border border-line-strong bg-surface px-3 py-2 text-sm text-ink"
              />
            </label>
            <div className="space-y-1">
              <div className="text-xs text-ink-muted">Execution target</div>
              <div className="flex flex-wrap gap-2 pt-0.5">
                <button
                  type="button"
                  onClick={() => setRunMode('local')}
                  className={`px-3 py-1.5 rounded-lg border text-sm font-medium ${
                    runMode === 'local'
                      ? 'bg-primary-600 border-primary-600 text-header'
                      : 'border-line-strong text-ink-muted hover:bg-canvas'
                  }`}
                >
                  Local machine
                </button>
                <button
                  type="button"
                  onClick={() => setRunMode('cluster')}
                  className={`px-3 py-1.5 rounded-lg border text-sm font-medium ${
                    runMode === 'cluster'
                      ? 'bg-primary-600 border-primary-600 text-header'
                      : 'border-line-strong text-ink-muted hover:bg-canvas'
                  }`}
                >
                  Cluster (SLURM) + rsync
                </button>
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-ink-muted">
                Experiments results directory (<code>EXPERIMENTS_ROOT</code>)
              </span>
              {isDesktop && (
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={openSettings}
                    className="inline-flex items-center gap-1 rounded-md border border-line-strong bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-surface-raised"
                  >
                    <Settings className="w-3.5 h-3.5" />
                    Change in Settings
                  </button>
                  <button
                    type="button"
                    onClick={() => void openExperimentsDir()}
                    className="inline-flex items-center gap-1 rounded-md border border-line-strong bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-surface-raised"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                    Open folder
                  </button>
                </div>
              )}
            </div>
            {isDesktop ? (
              <div className="rounded-md border border-line bg-canvas px-3 py-2 font-mono text-xs text-ink break-all">
                {experimentsDir}
              </div>
            ) : (
              <input
                type="text"
                value={manualExperimentsDir}
                onChange={(event) => setManualExperimentsDir(event.target.value)}
                placeholder="./experiments"
                className="w-full rounded-md border border-line-strong bg-surface px-3 py-2 font-mono text-xs text-ink"
              />
            )}
          </div>

          {runMode === 'cluster' && (
            <div className="space-y-3 rounded-lg border border-line bg-canvas p-3">
              <div className="grid gap-3 md:grid-cols-2">
                <label className="block text-xs text-ink-muted">
                  Remote SSH host
                  <input
                    type="text"
                    value={remoteHost}
                    onChange={(event) => setRemoteHost(event.target.value)}
                    placeholder="user@cluster.example.edu"
                    className="mt-1 w-full rounded-md border border-line-strong bg-surface px-3 py-2 font-mono text-xs text-ink"
                  />
                </label>
                <label className="block text-xs text-ink-muted">
                  Remote results directory (optional)
                  <input
                    type="text"
                    value={remoteResultsDir}
                    onChange={(event) => setRemoteResultsDir(event.target.value)}
                    placeholder={`$DATA/pe-hub/pipeline_logs/${slugifyBenchmarkName(runName || 'pe-hub-pipeline')}`}
                    className="mt-1 w-full rounded-md border border-line-strong bg-surface px-3 py-2 font-mono text-xs text-ink"
                  />
                </label>
              </div>
              <div className="space-y-1">
                <div className="text-xs font-medium text-ink-muted">
                  Rsync results back to PE Hub
                </div>
                <pre className="overflow-auto rounded-md border border-line bg-surface p-2.5 font-mono text-xs text-ink">
                  {pipelineRsyncCommand}
                </pre>
              </div>
            </div>
          )}

          <LocalRunPanel
            isDesktop={isDesktop}
            envReady={Boolean(desktopStatus?.envReady)}
            runMode={runMode}
            experimentsDir={experimentsDir}
            slug={slugifyBenchmarkName(runName || 'pe-hub-pipeline')}
            scriptsRoot={desktopStatus?.scriptsRoot ?? null}
            needsScripts={false}
            canStart={nodes.length > 0}
            getScript={() => buildScript()}
          />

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
            {runMode === 'cluster' && (
              <CopyCliButton
                label="Copy rsync"
                disabled={nodes.length === 0}
                getText={() => pipelineRsyncCommand}
              />
            )}
          </div>
          {error && (
            <ErrorAlert message={error} onDismiss={() => setError(null)} />
          )}
        </div>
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
