import { Handle, Position, type NodeProps } from '@xyflow/react'
import clsx from 'clsx'
import { PORT_COLORS, type PipelinePortKind } from '@apps/ensemble/utils/pipelineGraphTypes'

export interface PortDef {
  id: string
  label: string
  port: PipelinePortKind
  side: 'in' | 'out'
}

interface PipelineNodeShellProps {
  title: string
  subtitle?: string
  selected?: boolean
  accentClass?: string
  ports: PortDef[]
  children?: React.ReactNode
  onBodyClick?: () => void
}

export function PipelineNodeShell({
  title,
  subtitle,
  selected,
  accentClass = 'border-line',
  ports,
  children,
  onBodyClick,
}: PipelineNodeShellProps) {
  const inputs = ports.filter((port) => port.side === 'in')
  const outputs = ports.filter((port) => port.side === 'out')

  return (
    <div
      className={clsx(
        'min-w-[11.5rem] rounded-xl border bg-surface shadow-sm text-ink',
        accentClass,
        selected && 'ring-2 ring-primary-500'
      )}
    >
      <button
        type="button"
        className="w-full text-left px-3 py-2 border-b border-line"
        onClick={onBodyClick}
      >
        <p className="text-[10px] uppercase tracking-wide text-ink-faint">{title}</p>
        {subtitle && <p className="text-sm font-semibold text-ink truncate">{subtitle}</p>}
      </button>

      <div className="relative px-3 py-2 space-y-1">
        {inputs.map((port, index) => (
          <div key={port.id} className="flex items-center gap-2 text-[11px] text-ink-muted">
            <Handle
              type="target"
              id={port.id}
              position={Position.Left}
              style={{
                top: 52 + index * 22,
                background: PORT_COLORS[port.port],
                width: 10,
                height: 10,
                border: '2px solid #f5efe4',
              }}
            />
            <span>{port.label}</span>
          </div>
        ))}

        {children}

        {outputs.map((port, index) => (
          <div
            key={port.id}
            className="flex items-center justify-end gap-2 text-[11px] text-ink-muted"
          >
            <span>{port.label}</span>
            <Handle
              type="source"
              id={port.id}
              position={Position.Right}
              style={{
                top: 52 + index * 22,
                background: PORT_COLORS[port.port],
                width: 10,
                height: 10,
                border: '2px solid #f5efe4',
              }}
            />
          </div>
        ))}
      </div>
    </div>
  )
}

export type PipelineFlowNodeProps = NodeProps & {
  data: Record<string, unknown>
}
