import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from 'react-query'
import clsx from 'clsx'
import Card from '@components/Card'
import LoadingSpinner from '@components/LoadingSpinner'
import ErrorAlert from '@components/ErrorAlert'
import SelectMenu from '@components/SelectMenu'
import api, { type WeightSet } from '@apps/ensemble/services/api'

function sourceBadgeClass(source: string): string {
  switch (source) {
    case 'vendor':
      return 'bg-surface-raised text-ink-muted border-line-strong'
    case 'plugin':
      return 'bg-amber-100 text-amber-900 border-amber-300'
    case 'trained':
      return 'bg-emerald-100 text-emerald-800 border-emerald-300'
    default:
      return 'bg-surface-raised text-ink-muted border-line'
  }
}

function extractErrorMessage(error: unknown): string {
  if (error && typeof error === 'object' && 'response' in error) {
    const response = (error as { response?: { data?: { detail?: string } } }).response
    if (typeof response?.data?.detail === 'string') return response.data.detail
  }
  if (error instanceof Error) return error.message
  return 'Request failed'
}

function metricSummary(metrics: WeightSet['metrics']): string {
  if (!metrics) return '—'
  const preferred = ['pearson', 'spearman', 'mse']
  const parts = preferred
    .filter((key) => typeof metrics[key] === 'number')
    .map((key) => `${key} ${Number(metrics[key]).toFixed(3)}`)
  return parts.length ? parts.join(' · ') : '—'
}

function weightKey(weight: WeightSet): string {
  return `${weight.model}:${weight.id}`
}

function isShipped(weight: WeightSet): boolean {
  return weight.source === 'vendor' || weight.source === 'plugin'
}

export default function WeightsPage() {
  const queryClient = useQueryClient()
  const [modelName, setModelName] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())

  const { data: models } = useQuery('models', () => api.listModels(), {
    select: (response) => response.data.models,
  })

  const {
    data: weights,
    isLoading,
    refetch,
  } = useQuery(['weights', modelName], () => api.listWeights(modelName || undefined), {
    select: (response) => response.data.weights,
  })

  const rows = weights ?? []
  const trainedRows = rows.filter((weight) => !isShipped(weight))
  const selectedRows = trainedRows.filter((weight) => selected.has(weightKey(weight)))
  const allTrainedSelected = trainedRows.length > 0 && selectedRows.length === trainedRows.length

  useEffect(() => {
    if (!weights) return
    const live = new Set(weights.filter((weight) => !isShipped(weight)).map(weightKey))
    setSelected((current) => {
      const next = new Set([...current].filter((key) => live.has(key)))
      return next.size === current.size ? current : next
    })
  }, [weights])

  const deleteMutation = useMutation(
    (weight: WeightSet) => api.deleteWeight(weight.model, weight.id),
    {
      onSuccess: (_response, weight) => {
        setError(null)
        setSelected((current) => {
          const next = new Set(current)
          next.delete(weightKey(weight))
          return next
        })
        void queryClient.invalidateQueries(['weights'])
        void queryClient.invalidateQueries(['model-weights'])
      },
      onError: (deleteError: unknown) => setError(extractErrorMessage(deleteError)),
    }
  )

  const deleteSelectedMutation = useMutation(
    (targets: WeightSet[]) =>
      api.deleteWeights(targets.map((weight) => ({ model: weight.model, id: weight.id }))),
    {
      onSuccess: (response) => {
        const refused = response.data.refused ?? []
        setError(refused.length ? refused.map((item) => item.error).join(' ') : null)
        const removed = new Set(
          (response.data.deleted ?? []).map((item) => `${item.model}:${item.id}`)
        )
        setSelected((current) => {
          const next = new Set([...current].filter((key) => !removed.has(key)))
          return next
        })
        void queryClient.invalidateQueries(['weights'])
        void queryClient.invalidateQueries(['model-weights'])
      },
      onError: (deleteError: unknown) => setError(extractErrorMessage(deleteError)),
    }
  )

  const busy = deleteMutation.isLoading || deleteSelectedMutation.isLoading

  const toggleRow = (weight: WeightSet) => {
    const key = weightKey(weight)
    setSelected((current) => {
      const next = new Set(current)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  }

  const toggleAllTrained = () => {
    setSelected((current) => {
      const next = new Set(current)
      if (allTrainedSelected) {
        for (const weight of trainedRows) next.delete(weightKey(weight))
      } else {
        for (const weight of trainedRows) next.add(weightKey(weight))
      }
      return next
    })
  }

  const deleteSelected = () => {
    if (!selectedRows.length) return
    const count = selectedRows.length
    const confirmed = window.confirm(
      count === 1
        ? `Delete trained weights ${selectedRows[0].model}/${selectedRows[0].id}?`
        : `Delete ${count} trained weight sets?`
    )
    if (confirmed) deleteSelectedMutation.mutate(selectedRows)
  }

  const modelOptions = [
    { value: '', label: 'All models' },
    ...(models ?? []).map((model) => ({ value: model.name, label: model.name })),
  ]

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-ink">Weights</h2>
        <p className="text-sm text-ink-muted mt-1">
          Trained checkpoints can be deleted. Vendor and plugin weights ship with the
          repository and stay registered.
        </p>
      </div>

      {error && <ErrorAlert message={error} onDismiss={() => setError(null)} />}

      <Card title="Registered weights">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="max-w-xs">
            <SelectMenu
              aria-label="Filter by model"
              value={modelName}
              onChange={(value) => {
                setModelName(value)
                setSelected(new Set())
              }}
              options={modelOptions}
            />
          </div>
          {selectedRows.length > 0 && (
            <button
              type="button"
              onClick={deleteSelected}
              disabled={busy}
              className="inline-flex items-center rounded-lg border border-red-300 bg-red-50 px-3 py-1.5 text-sm font-medium text-red-700 hover:bg-red-100 disabled:opacity-50"
            >
              Delete selected ({selectedRows.length})
            </button>
          )}
        </div>

        {isLoading ? (
          <LoadingSpinner />
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="border-b border-line text-left text-ink-faint">
                  <th className="py-2 pr-3">
                    <input
                      type="checkbox"
                      aria-label="Select trained weights"
                      checked={allTrainedSelected}
                      disabled={busy || trainedRows.length === 0}
                      onChange={toggleAllTrained}
                      className="rounded border-line-strong disabled:opacity-40"
                    />
                  </th>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Id</th>
                  <th className="py-2 pr-4">Label</th>
                  <th className="py-2 pr-4">Source</th>
                  <th className="py-2 pr-4">Created</th>
                  <th className="py-2 pr-4">Metrics</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((weight) => {
                  const shipped = isShipped(weight)
                  const key = weightKey(weight)
                  return (
                    <tr key={key} className="border-b border-line">
                      <td className="py-3 pr-3">
                        <input
                          type="checkbox"
                          aria-label={`Select ${weight.model}/${weight.id}`}
                          checked={!shipped && selected.has(key)}
                          disabled={shipped || busy}
                          title={
                            shipped ? 'Shipped weights are removed by pull request' : undefined
                          }
                          onChange={() => toggleRow(weight)}
                          className="rounded border-line-strong disabled:opacity-40"
                        />
                      </td>
                      <td className="py-3 pr-4 font-mono text-ink">{weight.model}</td>
                      <td className="py-3 pr-4 font-mono text-xs text-ink-muted">{weight.id}</td>
                      <td className="py-3 pr-4">{weight.label}</td>
                      <td className="py-3 pr-4">
                        <span
                          className={clsx(
                            'inline-flex rounded-full border px-2 py-0.5 text-xs font-medium',
                            sourceBadgeClass(weight.source)
                          )}
                        >
                          {weight.source}
                        </span>
                      </td>
                      <td className="py-3 pr-4 text-ink-faint">
                        {weight.created_at ? weight.created_at.slice(0, 10) : '—'}
                      </td>
                      <td className="py-3 pr-4 text-ink-muted">{metricSummary(weight.metrics)}</td>
                      <td className="py-3">
                        <button
                          type="button"
                          className="text-red-700 hover:underline disabled:cursor-not-allowed disabled:opacity-40 disabled:no-underline"
                          disabled={shipped || busy}
                          title={
                            shipped
                              ? 'Shipped weights are removed by pull request'
                              : 'Delete this trained weight set'
                          }
                          onClick={() => {
                            const confirmed = window.confirm(
                              `Delete trained weights ${weight.model}/${weight.id}?`
                            )
                            if (confirmed) deleteMutation.mutate(weight)
                          }}
                        >
                          Delete
                        </button>
                      </td>
                    </tr>
                  )
                })}
                {!rows.length && (
                  <tr>
                    <td colSpan={8} className="py-6 text-center text-ink-faint">
                      No weights registered
                      {modelName ? ` for ${modelName}` : ''}. Train a model to add one.
                      <button
                        type="button"
                        className="ml-2 text-primary-700 hover:underline"
                        onClick={() => void refetch()}
                      >
                        Refresh
                      </button>
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  )
}
