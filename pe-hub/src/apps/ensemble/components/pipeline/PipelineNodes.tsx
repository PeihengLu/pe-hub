import { memo, useEffect, useMemo } from 'react'
import { Handle, Position, useUpdateNodeInternals, type NodeProps } from '@xyflow/react'
import clsx from 'clsx'
import {
  PORT_COLORS,
  summarizeData,
  weightOutPorts,
  type DataNodeData,
  type EnsembleNodeData,
  type EvaluateNodeData,
  type FineTuneNodeData,
  type ModelNodeData,
  type PipelinePortKind,
  type TrainNodeData,
  type TuneNodeData,
} from '@apps/ensemble/utils/pipelineGraphTypes'
import { ensembleMemberCount } from '@apps/ensemble/utils/pipelineConnections'

function PortHandle({
  id,
  port,
  type,
}: {
  id: string
  port: PipelinePortKind
  type: 'source' | 'target'
}) {
  return (
    <Handle
      id={id}
      type={type}
      position={type === 'target' ? Position.Left : Position.Right}
      style={{
        background: PORT_COLORS[port],
        width: 11,
        height: 11,
        border: '2px solid #f5efe4',
      }}
    />
  )
}

function NodeCard({
  selected,
  kind,
  label,
  detail,
  children,
}: {
  selected?: boolean
  kind: string
  label: string
  detail?: string
  children?: React.ReactNode
}) {
  return (
    <div
      className={clsx(
        'relative min-w-[13rem] rounded-xl border border-line bg-surface shadow-sm',
        selected && 'ring-2 ring-primary-500'
      )}
    >
      <div className="w-full rounded-t-xl px-3 py-2 text-left border-b border-line">
        <p className="text-[10px] font-medium uppercase tracking-wide text-ink-faint">{kind}</p>
        <p className="text-sm font-semibold text-ink truncate">{label}</p>
        {detail && <p className="text-[11px] text-ink-muted truncate mt-0.5">{detail}</p>}
      </div>
      {children}
    </div>
  )
}

function PortRows({
  inputs,
  outputs,
}: {
  inputs: Array<{ id: string; label: string; port: PipelinePortKind }>
  outputs: Array<{ id: string; label: string; port: PipelinePortKind }>
}) {
  const rows = Math.max(inputs.length, outputs.length, 1)
  return (
    <div className="py-2 space-y-1.5">
      {Array.from({ length: rows }, (_, index) => {
        const input = inputs[index]
        const output = outputs[index]
        return (
          <div
            key={index}
            className="relative flex items-center justify-between gap-3 px-3 min-h-[1.25rem]"
          >
            {input && <PortHandle id={input.id} port={input.port} type="target" />}
            <span className="text-[11px] leading-none text-ink-muted">{input?.label ?? ''}</span>
            <span className="text-[11px] leading-none text-ink-muted text-right">
              {output?.label ?? ''}
            </span>
            {output && <PortHandle id={output.id} port={output.port} type="source" />}
          </div>
        )
      })}
    </div>
  )
}

type FoldPort = { id: string; label: string }

export const ModelPipelineNode = memo(function ModelPipelineNode(props: NodeProps) {
  const data = props.data as unknown as ModelNodeData
  return (
    <NodeCard selected={props.selected} kind="Model" label={data.label} detail={data.modelName}>
      <PortRows inputs={[]} outputs={[{ id: 'model', label: 'model', port: 'model' }]} />
    </NodeCard>
  )
})

export const DataPipelineNode = memo(function DataPipelineNode(props: NodeProps) {
  const data = props.data as unknown as DataNodeData
  return (
    <NodeCard
      selected={props.selected}
      kind={`Data · ${data.mode}`}
      label={data.label}
      detail={summarizeData(data.data)}
    >
      <PortRows inputs={[]} outputs={[{ id: 'data', label: 'data', port: 'data' }]} />
      <p className="px-3 pb-2 text-[10px] text-ink-faint">Double-click to edit dataset</p>
    </NodeCard>
  )
})

export const TunePipelineNode = memo(function TunePipelineNode(props: NodeProps) {
  const data = props.data as unknown as TuneNodeData
  const updateNodeInternals = useUpdateNodeInternals()
  const outputs = useMemo(() => {
    const list: Array<{ id: string; label: string; port: PipelinePortKind }> = [
      { id: 'hparams', label: 'hparams', port: 'hparams' },
    ]
    if (data.registerBestWeights) {
      list.push({ id: 'weights', label: 'weights', port: 'weights' })
    }
    return list
  }, [data.registerBestWeights])

  useEffect(() => {
    updateNodeInternals(props.id)
  }, [props.id, outputs.length, updateNodeInternals])

  return (
    <NodeCard
      selected={props.selected}
      kind="Tune"
      label={data.label}
      detail={`${data.nTrials} trials · ${data.device}`}
    >
      <PortRows
        inputs={[
          { id: 'model', label: 'model', port: 'model' },
          { id: 'data', label: 'data', port: 'data' },
        ]}
        outputs={outputs}
      />
    </NodeCard>
  )
})

export const TrainPipelineNode = memo(function TrainPipelineNode(props: NodeProps) {
  const data = props.data as unknown as TrainNodeData & { _foldPorts?: FoldPort[] }
  const updateNodeInternals = useUpdateNodeInternals()
  const outputs = (data._foldPorts ?? weightOutPorts(undefined)).map((port) => ({
    id: port.id,
    label: port.label,
    port: 'weights' as const,
  }))
  const outputKey = outputs.map((port) => port.id).join(',')

  useEffect(() => {
    updateNodeInternals(props.id)
  }, [props.id, outputKey, updateNodeInternals])

  return (
    <NodeCard
      selected={props.selected}
      kind="Train"
      label={data.label}
      detail={`${data.device} · ${data.optimizer || 'adam'}`}
    >
      <PortRows
        inputs={[
          { id: 'model', label: 'model', port: 'model' },
          { id: 'data', label: 'data', port: 'data' },
          { id: 'hparams', label: 'hparams (opt)', port: 'hparams' },
        ]}
        outputs={outputs}
      />
    </NodeCard>
  )
})

export const FineTunePipelineNode = memo(function FineTunePipelineNode(props: NodeProps) {
  const data = props.data as unknown as FineTuneNodeData & { _foldPorts?: FoldPort[] }
  const updateNodeInternals = useUpdateNodeInternals()
  const outputs = (data._foldPorts ?? weightOutPorts(undefined)).map((port) => ({
    id: port.id,
    label: port.label,
    port: 'weights' as const,
  }))
  const outputKey = outputs.map((port) => port.id).join(',')

  useEffect(() => {
    updateNodeInternals(props.id)
  }, [props.id, outputKey, updateNodeInternals])

  return (
    <NodeCard
      selected={props.selected}
      kind="Fine-tune"
      label={data.label}
      detail={`${data.device} · ${data.optimizer || 'adam'}`}
    >
      <PortRows
        inputs={[
          { id: 'model', label: 'model', port: 'model' },
          { id: 'data', label: 'data', port: 'data' },
          { id: 'weights', label: 'pretrained', port: 'weights' },
          { id: 'hparams', label: 'hparams (opt)', port: 'hparams' },
        ]}
        outputs={outputs}
      />
    </NodeCard>
  )
})

export const EnsemblePipelineNode = memo(function EnsemblePipelineNode(props: NodeProps) {
  const data = props.data as unknown as EnsembleNodeData
  const updateNodeInternals = useUpdateNodeInternals()
  const slots = ensembleMemberCount(data)
  const inputs = Array.from({ length: slots }, (_, index) => ({
    id: `weights_in_${index}`,
    label: `member ${index + 1}`,
    port: 'weights' as const,
  }))

  useEffect(() => {
    updateNodeInternals(props.id)
  }, [props.id, slots, updateNodeInternals])

  return (
    <NodeCard
      selected={props.selected}
      kind={`Ensemble · ${data.ensembleKind}`}
      label={data.label}
      detail={data.ensembleKind === 'join' ? data.combine : 'mean ± uncertainty'}
    >
      <PortRows
        inputs={inputs}
        outputs={[{ id: 'ensemble', label: 'ensemble', port: 'ensemble' }]}
      />
    </NodeCard>
  )
})

export const EvaluatePipelineNode = memo(function EvaluatePipelineNode(props: NodeProps) {
  const data = props.data as unknown as EvaluateNodeData
  return (
    <NodeCard selected={props.selected} kind="Evaluate" label={data.label} detail={data.device}>
      <PortRows
        inputs={[
          { id: 'model', label: 'model', port: 'model' },
          { id: 'data', label: 'data (eval)', port: 'data' },
          { id: 'weights', label: 'weights', port: 'weights' },
        ]}
        outputs={[]}
      />
    </NodeCard>
  )
})

export const pipelineNodeTypes = {
  model: ModelPipelineNode,
  data: DataPipelineNode,
  tune: TunePipelineNode,
  train: TrainPipelineNode,
  fine_tune: FineTunePipelineNode,
  ensemble: EnsemblePipelineNode,
  evaluate: EvaluatePipelineNode,
}
