import { Fragment, useState } from 'react'
import {
  cellLineLabel,
  conditionById,
  conditionGroups,
  datasetSummary,
  fixedParamsFor,
  modelById,
  modelsInOrder,
  peSystemLabel,
  protocolMatchesRecorded,
  protocolSummary,
} from '@apps/ensemble/experiments/catalog'
import {
  buildMatrix,
  cellLookup,
  formatMeanStd,
  formatNumber,
  type ExperimentSpec,
} from '@apps/ensemble/experiments/matrix'

export default function ExperimentRunTable({ spec }: { spec: ExperimentSpec }) {
  const [openKey, setOpenKey] = useState<string | null>(null)
  const models = modelsInOrder(spec.modelIds)
  const groups = conditionGroups(spec.conditionIds)
  const cells = cellLookup(buildMatrix(spec))
  const recorded = protocolMatchesRecorded(spec.protocol)
  const runCount = models.length * groups.reduce((sum, group) => sum + group.conditions.length, 0)

  if (models.length === 0 || runCount === 0) {
    return <p className="text-sm text-ink-muted">Choose at least one model and one condition.</p>
  }

  return (
    <div className="space-y-4">
      <p className="text-sm text-ink-muted">{protocolSummary(spec.protocol)}</p>
      {!recorded && (
        <p className="text-sm text-amber-800">
          This protocol differs from the recorded from-scratch holdout, so test metrics stay blank.
          The search ranges below are still the Optuna spaces those jobs used.
        </p>
      )}

      <div className="grid gap-3 lg:grid-cols-2">
        {models.map((model) => (
          <div key={model.id} className="rounded-lg border border-line bg-canvas p-3">
            <h3 className="text-sm font-semibold text-ink">{model.label}</h3>
            <p className="text-xs text-ink-faint mt-0.5">Optuna objective: {model.objective}</p>
            <div className="mt-2 grid gap-3 sm:grid-cols-2">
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
          </div>
        ))}
      </div>

      <div className="overflow-x-auto border border-line rounded-xl">
        <table className="min-w-full text-sm">
          <thead>
            <tr className="border-b border-line bg-canvas text-left">
              <th className="px-3 py-2 font-semibold text-ink-muted">Model</th>
              <th className="px-3 py-2 font-semibold text-ink-muted">Condition</th>
              <th className="px-3 py-2 font-semibold text-ink-muted">Cell line</th>
              <th className="px-3 py-2 font-semibold text-ink-muted">PE</th>
              <th className="px-3 py-2 font-semibold text-ink-muted">Datasheet</th>
              <th className="px-3 py-2 font-semibold text-ink-muted">Pearson</th>
              <th className="px-3 py-2 font-semibold text-ink-muted">Spearman</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((group) => (
              <Fragment key={group.group}>
              {group.conditions.flatMap((condition) => [
                <tr key={`${group.group}:${condition.id}`} className="bg-canvas/70">
                  <td
                    colSpan={7}
                    className="px-3 py-1.5 text-xs font-semibold text-ink"
                  >
                    {group.group}
                    <span className="font-normal text-ink-faint"> · {condition.column}</span>
                  </td>
                </tr>,
                ...models.flatMap((model) => {
                  const key = `${model.id}:${condition.id}`
                  const cell = cells.get(`${model.id}\0${condition.id}`)
                  const open = openKey === key
                  return [
                    <tr key={key} className="border-t border-line">
                      <td className="px-3 py-2">
                        <button
                          type="button"
                          onClick={() => setOpenKey(open ? null : key)}
                          className="font-medium text-ink text-left hover:text-primary-700"
                          aria-expanded={open}
                        >
                          {open ? '▾' : '▸'} {model.label}
                        </button>
                      </td>
                      <td className="px-3 py-2 text-ink">{condition.column}</td>
                      <td className="px-3 py-2 text-ink-muted">{cellLineLabel(condition.cellLine)}</td>
                      <td className="px-3 py-2 text-ink-muted">{peSystemLabel(condition.peSystem)}</td>
                      <td className="px-3 py-2 text-ink-muted">{datasetSummary(condition)}</td>
                      <td className="px-3 py-2 font-mono text-xs text-ink">
                        {formatMeanStd(cell?.pearson ?? null)}
                      </td>
                      <td className="px-3 py-2 font-mono text-xs text-ink">
                        {formatMeanStd(cell?.spearman ?? null)}
                      </td>
                    </tr>,
                    open && cell ? (
                      <tr key={`${key}:detail`} className="border-t border-line">
                        <td colSpan={7} className="px-3 pb-3">
                          <SeedDetail
                            modelId={model.id}
                            conditionId={condition.id}
                            points={cell.points}
                            seeds={cell.seeds}
                            nTrials={spec.protocol.nTrials}
                          />
                        </td>
                      </tr>
                    ) : null,
                  ]
                }),
              ])}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function SeedDetail({
  modelId,
  conditionId,
  points,
  seeds,
  nTrials,
}: {
  modelId: string
  conditionId: string
  points: ReturnType<typeof buildMatrix>[number]['points']
  seeds: number[]
  nTrials: number
}) {
  const model = modelById(modelId)
  const condition = conditionById(conditionId)
  if (!model || !condition) return null

  return (
    <div className="mt-3 rounded-lg bg-canvas p-3 text-xs text-ink space-y-2">
      <p>
        <span className="text-ink-faint">Study </span>
        {condition.study}
        <span className="text-ink-faint"> · datasets </span>
        {condition.datasets.join(', ')}
        <span className="text-ink-faint"> · split </span>
        locus-grouped holdout, test loci excluded from training
      </p>
      <p>
        <span className="text-ink-faint">Trials </span>
        {`${Math.round(nTrials)} Optuna trials on each of ${seeds.length} seeds. Searched: ${model.searched.map((param) => `${param.label} ${param.range}`).join('; ')}.`}
      </p>
      {points.length === 0 ? (
        <p className="text-ink-muted">No recorded seed results for this cell.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full">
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
              {points.map((point) => (
                <tr key={point.seed} className="border-t border-line font-mono">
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
