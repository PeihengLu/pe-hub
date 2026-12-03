import { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  MODEL_COLORS,
  cellLineLabel,
  conditionById,
  conditionGroups,
  conditionsInOrder,
  datasetSummary,
  fixedParamsFor,
  modelById,
  modelsInOrder,
  peSystemLabel,
  protocolSummary,
  textOnColor,
  type MetricName,
} from '@apps/ensemble/experiments/catalog'
import {
  buildMatrix,
  cellLookup,
  correlationColor,
  correlationTextColor,
  filledCellCount,
  formatMeanStd,
  formatNumber,
  statFor,
  type ExperimentSpec,
  type MatrixCell,
  type SummaryStat,
} from '@apps/ensemble/experiments/matrix'

const MISSING = '#F4F4F4'
const METRICS: { id: MetricName; title: string; axis: string }[] = [
  { id: 'pearson', title: 'Pearson r', axis: 'Pearson r' },
  { id: 'spearman', title: 'Spearman ρ', axis: 'Spearman ρ' },
]

function Heatmap({
  spec,
  metric,
  title,
  selectedKey,
  onSelect,
}: {
  spec: ExperimentSpec
  metric: MetricName
  title: string
  selectedKey: string | null
  onSelect: (key: string) => void
}) {
  const models = modelsInOrder(spec.modelIds)
  const conditions = conditionsInOrder(spec.conditionIds)
  const groups = conditionGroups(spec.conditionIds)
  const cells = useMemo(() => cellLookup(buildMatrix(spec)), [spec])

  if (models.length === 0 || conditions.length === 0) {
    return null
  }

  return (
    <div>
      <p className="text-sm font-medium text-ink mb-2">{title}</p>
      <div className="overflow-x-auto">
        <table className="border-collapse text-center" aria-label={title}>
          <thead>
            <tr>
              <th className="sticky left-0 bg-surface" />
              {groups.map((group) => (
                <th
                  key={group.group}
                  colSpan={group.conditions.length}
                  className="px-2 py-1 text-[11px] font-semibold border border-white"
                  style={{
                    background: group.color,
                    color: textOnColor(group.color),
                  }}
                >
                  {group.group}
                </th>
              ))}
            </tr>
            <tr>
              <th className="sticky left-0 bg-surface" />
              {conditions.map((condition) => (
                <th
                  key={condition.id}
                  className="px-1 py-1 text-[11px] font-medium text-ink-muted border border-line min-w-[4.75rem]"
                >
                  {condition.column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((model) => (
              <tr key={model.id}>
                <th className="sticky left-0 bg-surface px-2 py-1 text-left text-xs font-semibold text-ink whitespace-nowrap border border-line">
                  {model.label}
                </th>
                {conditions.map((condition) => {
                  const key = `${model.id}\0${condition.id}`
                  const cell = cells.get(key)
                  const stat = statFor(cell, metric)
                  const selected = selectedKey === key
                  return (
                    <td key={condition.id} className="p-0 border border-white min-w-[4.75rem]">
                      <button
                        type="button"
                        onClick={() => onSelect(key)}
                        aria-pressed={selected}
                        className="w-full px-1 py-2 text-[11px] font-mono"
                        style={{
                          background: stat ? correlationColor(stat.mean) : MISSING,
                          color: stat ? correlationTextColor(stat.mean) : '#8A756C',
                          outline: selected ? '2px solid #2a1a1c' : '2px solid transparent',
                          outlineOffset: '-2px',
                        }}
                        title={cellTitle(model.label, condition.column, condition.group, stat)}
                      >
                        {formatMeanStd(stat)}
                      </button>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function cellTitle(
  model: string,
  column: string,
  group: string,
  stat: SummaryStat | null
): string {
  if (!stat) return `${model} · ${group} ${column}: no recorded result`
  return `${model} · ${group} ${column}: ${stat.mean.toFixed(3)} ± ${stat.std.toFixed(3)} (n=${stat.n})`
}

function ComparisonBars({ spec, cells }: { spec: ExperimentSpec; cells: MatrixCell[] }) {
  const [metric, setMetric] = useState<MetricName>('pearson')
  const models = modelsInOrder(spec.modelIds)
  const conditions = conditionsInOrder(spec.conditionIds)
  const lookup = useMemo(() => cellLookup(cells), [cells])
  const data = conditions.map((condition) => {
    const row: Record<string, string | number | null> = {
      label: `${condition.group} · ${condition.column}`,
    }
    for (const model of models) {
      const stat = statFor(lookup.get(`${model.id}\0${condition.id}`), metric)
      row[model.id] = stat ? Number(stat.mean.toFixed(3)) : null
      row[`${model.id}Std`] = stat ? Number(stat.std.toFixed(3)) : 0
    }
    return row
  })
  const axis = metric === 'pearson' ? 'Pearson r' : 'Spearman ρ'

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-medium text-ink">Mean ± s.d. by condition</p>
        <div className="inline-flex rounded-lg border border-line overflow-hidden">
          {METRICS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setMetric(item.id)}
              className={`px-3 py-1 text-sm ${
                metric === item.id ? 'bg-primary-600 text-header' : 'text-ink-muted hover:bg-canvas'
              }`}
            >
              {item.title}
            </button>
          ))}
        </div>
      </div>
      <div className="overflow-x-auto">
        <div style={{ width: Math.max(640, conditions.length * 84), height: 320 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 64 }}>
              <CartesianGrid stroke="#d4c4b0" vertical={false} />
              <XAxis
                dataKey="label"
                interval={0}
                angle={-35}
                textAnchor="end"
                height={70}
                tick={{ fontSize: 11, fill: '#5c4a45' }}
              />
              <YAxis
                domain={[0, 1]}
                tick={{ fontSize: 11, fill: '#5c4a45' }}
                label={{ value: axis, angle: -90, position: 'insideLeft', fill: '#5c4a45', fontSize: 12 }}
              />
              <Tooltip
                cursor={{ fill: 'rgba(42, 26, 28, 0.04)' }}
                formatter={(value, name) => {
                  const model = modelById(String(name))
                  const numeric = typeof value === 'number' ? value.toFixed(3) : '—'
                  return [numeric, model?.label ?? String(name)]
                }}
              />
              {models.map((model) => (
                <Bar
                  key={model.id}
                  dataKey={model.id}
                  name={model.id}
                  fill={MODEL_COLORS[model.id] ?? '#8A756C'}
                  maxBarSize={18}
                >
                  <ErrorBar dataKey={`${model.id}Std`} width={3} strokeWidth={1} stroke="#2a1a1c" />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}

function SelectedRun({ spec, cell }: { spec: ExperimentSpec; cell: MatrixCell }) {
  const model = modelById(cell.modelId)
  const condition = conditionById(cell.conditionId)
  if (!model || !condition) return null
  const searched = model.searched.map((param) => `${param.label} ${param.range}`).join('; ')

  return (
    <div className="rounded-lg border border-line bg-canvas p-3 space-y-3">
      <div>
        <p className="text-sm font-semibold text-ink">
          {model.label} · {condition.group} {condition.column}
        </p>
        <p className="text-xs text-ink-muted mt-1">
          {cellLineLabel(condition.cellLine)} {peSystemLabel(condition.peSystem)} · study{' '}
          {condition.study} · {datasetSummary(condition)}
          {condition.datasets.length > 1 ? ` (${condition.datasets.join(', ')})` : ''}
        </p>
        <p className="text-xs text-ink-faint mt-1">{protocolSummary(spec.protocol)}</p>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <p className="text-xs font-medium text-ink-muted mb-1">Fixed</p>
          <ul className="text-xs text-ink space-y-0.5">
            {fixedParamsFor(model, spec.protocol).map((param) => (
              <li key={param.key}>
                <span className="text-ink-faint">{param.label}: </span>
                {param.value}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <p className="text-xs font-medium text-ink-muted mb-1">Searched, per seed</p>
          <ul className="text-xs text-ink space-y-0.5">
            {model.searched.map((param) => (
              <li key={param.key}>
                <span className="text-ink-faint">{param.label}: </span>
                {param.range}
              </li>
            ))}
          </ul>
        </div>
      </div>
      <p className="text-xs text-ink-muted">
        {`${Math.round(spec.protocol.nTrials)} Optuna trials on each seed. Objective: ${model.objective}. Searched: ${searched}.`}
      </p>
      {cell.points.length === 0 ? (
        <p className="text-sm text-ink-muted">
          No recorded test metrics for this cell. Numbers attach when the protocol matches the
          recorded from-scratch holdout and this model was part of that matrix.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full text-xs">
            <thead>
              <tr className="text-left text-ink-faint">
                <th className="pr-3 py-1 font-medium">Seed</th>
                <th className="pr-3 py-1 font-medium">Pearson</th>
                <th className="pr-3 py-1 font-medium">Spearman</th>
                <th className="pr-3 py-1 font-medium">MSE</th>
                <th className="pr-3 py-1 font-medium">Best trial</th>
                <th className="pr-3 py-1 font-medium">Objective</th>
                <th className="py-1 font-medium">Weights</th>
              </tr>
            </thead>
            <tbody>
              {cell.points.map((point) => (
                <tr key={point.seed} className="border-t border-line font-mono text-ink">
                  <td className="pr-3 py-1">{point.seed}</td>
                  <td className="pr-3 py-1">{formatNumber(point.pearson)}</td>
                  <td className="pr-3 py-1">{formatNumber(point.spearman)}</td>
                  <td className="pr-3 py-1">{formatNumber(point.mse)}</td>
                  <td className="pr-3 py-1">{point.bestTrial}</td>
                  <td className="pr-3 py-1">{formatNumber(point.bestValue)}</td>
                  <td className="py-1">{point.weightsId}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

export default function ExperimentFigures({ spec }: { spec: ExperimentSpec }) {
  const cells = useMemo(() => buildMatrix(spec), [spec])
  const filled = filledCellCount(cells)
  const conditionCount = conditionsInOrder(spec.conditionIds).length
  const [selectedKey, setSelectedKey] = useState<string | null>(null)
  const activeKey =
    selectedKey && cells.some((cell) => `${cell.modelId}\0${cell.conditionId}` === selectedKey)
      ? selectedKey
      : cells[0]
        ? `${cells[0].modelId}\0${cells[0].conditionId}`
        : null
  const selected = cells.find((cell) => `${cell.modelId}\0${cell.conditionId}` === activeKey)

  return (
    <section className="space-y-4 border border-line rounded-xl p-4 bg-surface-raised">
      <div>
        <h3 className="text-base font-semibold text-ink">{spec.name}</h3>
        <p className="text-xs text-ink-faint mt-1">
          {filled} of {cells.length} cells have test metrics · {conditionCount} conditions. Click a
          cell for its conditions and hyperparameters.
        </p>
      </div>
      {cells.length === 0 ? (
        <p className="text-sm text-ink-muted">Choose at least one model and one condition.</p>
      ) : (
        <>
          <div className="flex items-center gap-3 text-xs text-ink-faint">
            <span>0</span>
            <div
              className="h-2 flex-1 max-w-xs rounded"
              style={{ background: 'linear-gradient(to right, #FFFFFF, #1F4E79)' }}
            />
            <span>1</span>
            <span>correlation</span>
          </div>
          <Heatmap
            spec={spec}
            metric="pearson"
            title="(a) Pearson r, mean ± s.d. over seeds"
            selectedKey={activeKey}
            onSelect={setSelectedKey}
          />
          <Heatmap
            spec={spec}
            metric="spearman"
            title="(b) Spearman ρ, mean ± s.d. over seeds"
            selectedKey={activeKey}
            onSelect={setSelectedKey}
          />
          {selected && <SelectedRun spec={spec} cell={selected} />}
          {filled > 0 && <ComparisonBars spec={spec} cells={cells} />}
        </>
      )}
    </section>
  )
}
