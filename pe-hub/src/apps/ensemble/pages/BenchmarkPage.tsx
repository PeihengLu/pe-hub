import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from 'react-query'
import { Play } from 'lucide-react'
import Card from '@components/Card'
import LoadingSpinner from '@components/LoadingSpinner'
import ErrorAlert from '@components/ErrorAlert'
import SelectMenu from '@components/SelectMenu'
import ComputeJobList from '@apps/ensemble/components/ComputeJobList'
import BenchmarkResultsTable from '@apps/ensemble/components/BenchmarkResultsTable'
import ModelDataPanel from '@apps/ensemble/components/ModelDataPanel'
import api from '@apps/ensemble/services/api'
import { DEFAULT_EVAL_SPLIT } from '@apps/ensemble/config/splitParams'
import {
  buildAutoTrainingBenchmarkRequest,
  buildBenchmarkRequestForGroup,
  buildBenchmarkSplitParams,
} from '@apps/ensemble/utils/benchmarkRequest'
import { resolveBatchGroups } from '@apps/ensemble/utils/batchGroups'
import { weightMenuEntries } from '@apps/ensemble/utils/weightSelectOptions'
import type { AttributeFilterRow, SplitStrategy } from '@apps/database/config/exportAttributes'
import type { ExportResponse } from '@apps/database/services/peDbApi'
import {
  jobStatusRefetchInterval,
  TERMINAL_JOB_STATUSES,
} from '@apps/ensemble/utils/jobStatus'
import { buildBenchmarkResultsExport } from '@apps/ensemble/utils/exportBenchmarkResults'
import {
  emptyBenchmarkResultsTable,
  loadBenchmarkResultsTable,
  mergeBenchmarkJobIntoTable,
  mergeBenchmarkJobsIntoTable,
  saveBenchmarkResultsTable,
  type BenchmarkTableMetric,
} from '@apps/ensemble/utils/benchmarkResultsTable'
import { downloadJson } from '@apps/database/utils/downloadCsv'
import type { BenchmarkJobStatusResponse } from '@apps/ensemble/services/api'
import CopyCliButton from '@apps/ensemble/components/CopyCliButton'
import {
  evaluationRequestToPeen,
  formatPeenCommands,
} from '@apps/ensemble/utils/peenCommand'

export default function BenchmarkPage() {
  const [modelName, setModelName] = useState('deepprime')
  const [weightId, setWeightId] = useState('')
  const [device, setDevice] = useState('auto')
  const [filterRows, setFilterRows] = useState<AttributeFilterRow[]>([])
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>(
    DEFAULT_EVAL_SPLIT.split_strategy
  )
  const [trainPct, setTrainPct] = useState(String(DEFAULT_EVAL_SPLIT.train_pct ?? 0.8))
  const [valPct, setValPct] = useState('0.15')
  const [testPct, setTestPct] = useState(String(DEFAULT_EVAL_SPLIT.test_pct ?? 0.2))
  const [cvFolds, setCvFolds] = useState('5')
  const [useOriginalFold, setUseOriginalFold] = useState(
    DEFAULT_EVAL_SPLIT.use_original_fold ?? true
  )
  const [originalFoldTestValue, setOriginalFoldTestValue] = useState(
    String(DEFAULT_EVAL_SPLIT.original_fold_test_value ?? -1)
  )
  const [splitRandomState, setSplitRandomState] = useState(
    String(DEFAULT_EVAL_SPLIT.split_random_state ?? 42)
  )
  const [batchBenchmark, setBatchBenchmark] = useState(false)
  const [previewData, setPreviewData] = useState<ExportResponse | undefined>()
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const [logText, setLogText] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [exportingResults, setExportingResults] = useState(false)
  const [queueProgress, setQueueProgress] = useState<{
    phase: 'discovering' | 'queueing'
    current: number
    total: number
  } | null>(null)
  const [resultsTable, setResultsTable] = useState(loadBenchmarkResultsTable)
  const [displayMetric, setDisplayMetric] = useState<BenchmarkTableMetric>('pearson')
  const logRef = useRef<HTMLPreElement>(null)
  const logOffsetRef = useRef(0)
  const ingestingRef = useRef(false)
  const queryClient = useQueryClient()

  const {
    data: models,
    isLoading: modelsLoading,
    isError: modelsError,
  } = useQuery('models', () => api.listModels(), {
    select: (response) => response.data.models,
  })

  const { data: weightSets, isFetching: weightsFetching } = useQuery(
    ['model-weights', modelName],
    () => api.listModelWeights(modelName),
    {
      enabled: Boolean(modelName),
      select: (response) => response.data.weights,
    }
  )

  const { data: devices } = useQuery('ensemble-devices', () => api.listDevices(), {
    select: (response) => response.data,
  })

  const { data: deviceStatus } = useQuery('benchmark-devices', () => api.listBenchmarkDevices(), {
    refetchInterval: 3000,
    select: (response) => response.data,
  })

  const { data: jobs, refetch: refetchJobs } = useQuery(
    'benchmark-jobs',
    () => api.listBenchmarkJobs(30),
    {
      refetchInterval: 3000,
      select: (response) => response.data.jobs,
    }
  )

  const { data: jobStatusResponse } = useQuery(
    ['benchmark-status', selectedJobId],
    () => api.getBenchmarkStatus(selectedJobId!),
    {
      enabled: Boolean(selectedJobId),
      refetchInterval: jobStatusRefetchInterval,
      refetchIntervalInBackground: true,
    }
  )
  const jobStatus = jobStatusResponse?.data as BenchmarkJobStatusResponse | undefined

  useEffect(() => {
    if (!jobStatus?.status || !TERMINAL_JOB_STATUSES.has(jobStatus.status)) return
    void queryClient.invalidateQueries('benchmark-jobs')
  }, [jobStatus?.status, queryClient])

  useEffect(() => {
    setWeightId('')
    setPreviewData(undefined)
  }, [modelName])

  useEffect(() => {
    setPreviewData(undefined)
  }, [filterRows, splitStrategy, trainPct, valPct, testPct, cvFolds, useOriginalFold, originalFoldTestValue, splitRandomState, batchBenchmark])

  useEffect(() => {
    if (!selectedJobId) return undefined
    let cancelled = false
    setLogText('')
    logOffsetRef.current = 0

    const pollLogs = async () => {
      try {
        const response = await api.getBenchmarkLogs(selectedJobId, logOffsetRef.current)
        if (cancelled) return
        if (response.data.log) {
          setLogText((prev) => prev + response.data.log)
          logOffsetRef.current = response.data.next_offset
        }
        if (TERMINAL_JOB_STATUSES.has(response.data.status)) {
          void queryClient.invalidateQueries(['benchmark-status', selectedJobId])
          void queryClient.invalidateQueries('benchmark-jobs')
        }
      } catch {
        // status endpoint surfaces terminal errors
      }
    }

    const interval = window.setInterval(pollLogs, 1500)
    pollLogs()
    return () => {
      cancelled = true
      window.clearInterval(interval)
    }
  }, [queryClient, selectedJobId])

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [logText])

  useEffect(() => {
    saveBenchmarkResultsTable(resultsTable)
  }, [resultsTable])

  useEffect(() => {
    if (!jobStatus || jobStatus.status !== 'succeeded' || !jobStatus.result?.metrics) return
    setResultsTable((prev) => mergeBenchmarkJobIntoTable(prev, jobStatus))
  }, [jobStatus])

  useEffect(() => {
    if (!jobs?.length) return
    const pending = jobs.filter(
      (job) =>
        job.status === 'succeeded' && !resultsTable.ingestedJobIds.includes(job.job_id)
    )
    if (pending.length === 0 || ingestingRef.current) return

    let cancelled = false
    ingestingRef.current = true

    void (async () => {
      try {
        const responses = await Promise.all(
          pending.map((job) => api.getBenchmarkStatus(job.job_id))
        )
        if (cancelled) return
        setResultsTable((prev) =>
          mergeBenchmarkJobsIntoTable(
            prev,
            responses.map((response) => response.data)
          )
        )
      } catch {
        // individual job status failures are surfaced elsewhere
      } finally {
        ingestingRef.current = false
      }
    })()

    return () => {
      cancelled = true
    }
  }, [jobs, resultsTable.ingestedJobIds])

  const incompleteRows = filterRows.filter(
    (row) => row.attribute !== '' && row.values.length === 0
  )
  const hasWeightSelection = weightId.trim().length > 0
  const hasRegisteredWeights = (weightSets?.length ?? 0) > 0
  const selectedWeight = weightSets?.find((weight) => weight.id === weightId)
  const isTrainedWeight = selectedWeight?.source === 'trained'
  const hasActiveFilters = filterRows.some(
    (row) => row.attribute !== '' && row.values.length > 0
  )
  const canUseAutoTrainingBenchmark =
    isTrainedWeight && !batchBenchmark && !hasActiveFilters
  const canSubmit =
    incompleteRows.length === 0 &&
    hasWeightSelection &&
    hasRegisteredWeights &&
    !weightsFetching &&
    (canUseAutoTrainingBenchmark || hasActiveFilters)

  const benchmarkMutation = useMutation(async () => {
    if (canUseAutoTrainingBenchmark) {
      const response = await api.benchmark(
        buildAutoTrainingBenchmarkRequest({
          modelName,
          device,
          weights: weightId,
        })
      )
      return { job_id: response.data.job_id, batch_count: 1 }
    }

    const split = buildBenchmarkSplitParams({
      strategy: splitStrategy,
      trainPct,
      valPct,
      testPct,
      cvFolds,
      useOriginalFold,
      originalFoldTestValue,
      randomState: splitRandomState,
      batchTraining: batchBenchmark,
    })

    if (batchBenchmark) {
      setQueueProgress({ phase: 'discovering', current: 0, total: 0 })
      const groups = await resolveBatchGroups(filterRows)
      if (groups.length === 0) {
        throw new Error('No datasheets matched your filters')
      }

      let lastJobId: string | null = null
      for (let index = 0; index < groups.length; index += 1) {
        const group = groups[index]
        setQueueProgress({ phase: 'queueing', current: index + 1, total: groups.length })
        const response = await api.benchmark(
          buildBenchmarkRequestForGroup({
            modelName,
            device,
            weights: weightId,
            split,
            filterRows,
            group,
          })
        )
        lastJobId = response.data.job_id
        void queryClient.invalidateQueries('benchmark-jobs')
      }
      setQueueProgress(null)
      return { job_id: lastJobId!, batch_count: groups.length }
    }

    const response = await api.benchmark(
      buildBenchmarkRequestForGroup({
        modelName,
        device,
        weights: weightId,
        split,
        filterRows,
      })
    )
    return { job_id: response.data.job_id, batch_count: 1 }
  })

  const handleExportSelected = async (selectedJobIds: string[]) => {
    if (selectedJobIds.length === 0) {
      return
    }

    setExportingResults(true)
    setError(null)

    try {
      const responses = await Promise.all(
        selectedJobIds.map((jobId) => api.getBenchmarkStatus(jobId))
      )
      const jobs = responses.map((response) => response.data)
      const exportableJobs = jobs.filter(
        (job): job is BenchmarkJobStatusResponse =>
          job.status === 'succeeded' && Boolean(job.result?.metrics)
      )

      if (exportableJobs.length === 0) {
        setError('No completed benchmark results in the selected jobs to export.')
        return
      }

      const payload = buildBenchmarkResultsExport(exportableJobs)
      if (payload.models.length === 0) {
        setError('Selected jobs have no exportable metrics.')
        return
      }

      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')
      downloadJson(`benchmark-results-${stamp}.json`, payload)
    } catch (err: unknown) {
      const message =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        (err as Error)?.message ||
        'Failed to export benchmark results'
      setError(message)
    } finally {
      setExportingResults(false)
    }
  }

  const handleClearResultsTable = () => {
    const empty = emptyBenchmarkResultsTable()
    setResultsTable(empty)
    saveBenchmarkResultsTable(empty)
  }

  const handleBenchmark = () => {
    if (!hasRegisteredWeights) {
      setError(`No weight sets are registered for ${modelName}. Check GET /models/${modelName}/weights.`)
      return
    }
    if (!hasWeightSelection) {
      setError('Select a weight set before starting the benchmark')
      return
    }
    if (!canSubmit) {
      setError('Complete all filter rows before starting the benchmark')
      return
    }
    setError(null)
    benchmarkMutation.mutate(undefined, {
      onSuccess: (result) => {
        setSelectedJobId(result.job_id)
        void refetchJobs()
      },
      onError: (err: any) => {
        setQueueProgress(null)
        setError(err.response?.data?.detail || err.message || 'Failed to queue benchmark job')
      },
      onSettled: () => {
        setQueueProgress(null)
      },
    })
  }

  const buildCliCommands = async (): Promise<string> => {
    if (canUseAutoTrainingBenchmark) {
      return evaluationRequestToPeen(
        buildAutoTrainingBenchmarkRequest({
          modelName,
          device,
          weights: weightId,
        })
      )
    }

    const split = buildBenchmarkSplitParams({
      strategy: splitStrategy,
      trainPct,
      valPct,
      testPct,
      cvFolds,
      useOriginalFold,
      originalFoldTestValue,
      randomState: splitRandomState,
      batchTraining: batchBenchmark,
    })

    if (batchBenchmark) {
      const groups = await resolveBatchGroups(filterRows)
      if (groups.length === 0) {
        throw new Error('No datasheets matched your filters')
      }
      return formatPeenCommands(
        groups.map((group) =>
          evaluationRequestToPeen(
            buildBenchmarkRequestForGroup({
              modelName,
              device,
              weights: weightId,
              split,
              filterRows,
              group,
            })
          )
        )
      )
    }

    return evaluationRequestToPeen(
      buildBenchmarkRequestForGroup({
        modelName,
        device,
        weights: weightId,
        split,
        filterRows,
      })
    )
  }

  if (modelsLoading) {
    return <LoadingSpinner message="Loading models..." />
  }

  if (modelsError) {
    return (
      <ErrorAlert message="Could not load models from the Ensemble API. Confirm pe-ensemble is running on port 8001 (or use ./scripts/start-all.sh)." />
    )
  }

  const statusLabel = (status: string, queuePosition?: number | null) => {
    if (status === 'queued' && queuePosition) return `queued (#${queuePosition})`
    return status
  }

  const metrics = jobStatus?.result?.metrics as Record<string, number> | undefined

  return (
    <div className="space-y-6">
      <Card title="Model Benchmark">
        <p className="text-ink-muted">
          Evaluate one registered weight set on a held-out PE Database split. For a matrix of
          models and datasheets under one protocol, use Experiments.
        </p>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <ModelDataPanel
          mode="benchmark"
          modelName={modelName}
          filterRows={filterRows}
          onFilterRowsChange={setFilterRows}
          splitStrategy={splitStrategy}
          onSplitStrategyChange={setSplitStrategy}
          trainPct={trainPct}
          onTrainPctChange={setTrainPct}
          valPct={valPct}
          onValPctChange={setValPct}
          testPct={testPct}
          onTestPctChange={setTestPct}
          cvFolds={cvFolds}
          onCvFoldsChange={setCvFolds}
          useOriginalFold={useOriginalFold}
          onUseOriginalFoldChange={setUseOriginalFold}
          originalFoldTestValue={originalFoldTestValue}
          onOriginalFoldTestValueChange={setOriginalFoldTestValue}
          splitRandomState={splitRandomState}
          onSplitRandomStateChange={setSplitRandomState}
          batchMode={batchBenchmark}
          onBatchModeChange={setBatchBenchmark}
          previewData={previewData}
          onPreviewDataChange={setPreviewData}
        />

        <Card title="Benchmark configuration">
          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-ink-muted mb-2">Model</label>
              <SelectMenu
                value={modelName}
                onChange={setModelName}
                aria-label="Model"
                options={
                  models?.map((model) => ({
                    value: model.name,
                    label: `${model.name} — ${model.description}`,
                  })) ?? []
                }
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-ink-muted mb-2">
                Weight set <span className="text-red-600">*</span>
              </label>
              <SelectMenu
                value={weightId}
                onChange={setWeightId}
                disabled={weightsFetching || !hasRegisteredWeights}
                aria-label="Weight set"
                placeholder={
                  weightsFetching
                    ? 'Loading weight sets…'
                    : hasRegisteredWeights
                      ? 'Select a weight set…'
                      : 'No weights registered'
                }
                options={weightMenuEntries(weightSets, (weight) => ({
                  value: weight.id,
                  label: `${weight.label}${weight.source === 'vendor' ? ' [vendor]' : ''}`,
                }))}
              />
              {!weightsFetching && !hasRegisteredWeights && (
                <p className="mt-1 text-xs text-amber-800">
                  No checkpoints found for {modelName}. Weights must be registered under{' '}
                  <code className="text-xs">services/pe-ensemble/weights/{modelName}/</code>.
                </p>
              )}
              {isTrainedWeight && !hasActiveFilters && !batchBenchmark && (
                <p className="mt-1 text-xs text-ink-muted">
                  This weight was trained in PE-Ensemble. The held-out test set from that
                  training run will be selected automatically — no dataset filters required.
                </p>
              )}
            </div>

            <div>
              <label className="block text-sm font-medium text-ink-muted mb-2">Device</label>
              <SelectMenu
                value={device}
                onChange={setDevice}
                aria-label="Device"
                options={[
                  {
                    value: 'auto',
                    label: `auto (${devices?.default ?? 'best available'})`,
                  },
                  ...(devices?.devices.map((item) => ({
                    value: item.device_id,
                    label: `${item.device_id} — ${item.name}`,
                  })) ?? []),
                ]}
              />
            </div>

            <div className="space-y-2">
              <button
                onClick={handleBenchmark}
                disabled={benchmarkMutation.isLoading || !canSubmit}
                className="w-full bg-primary-600 hover:bg-primary-700 disabled:bg-surface-raised disabled:text-ink-faint text-header font-semibold py-2 px-4 rounded-lg flex items-center justify-center gap-2"
              >
                <Play className="w-4 h-4" />
                {benchmarkMutation.isLoading
                  ? queueProgress?.phase === 'discovering'
                    ? 'Finding datasheets…'
                    : queueProgress && queueProgress.total > 0
                      ? `Queueing ${queueProgress.current}/${queueProgress.total}…`
                      : 'Queueing…'
                  : batchBenchmark
                    ? 'Start batch benchmark'
                    : 'Start benchmark'}
              </button>
              <CopyCliButton
                disabled={!canSubmit}
                getText={async () => {
                  try {
                    return await buildCliCommands()
                  } catch (err) {
                    setError((err as Error)?.message || 'Failed to build CLI command')
                    return ''
                  }
                }}
              />
            </div>

            {benchmarkMutation.isSuccess && benchmarkMutation.data.batch_count > 1 && (
              <p className="text-sm text-emerald-700">
                Queued {benchmarkMutation.data.batch_count} benchmark jobs.
              </p>
            )}

            {error && <ErrorAlert message={error} onDismiss={() => setError(null)} />}
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ComputeJobList
          jobs={jobs}
          selectedJobId={selectedJobId}
          onSelectJob={setSelectedJobId}
          onJobKilled={(jobId) => {
            if (selectedJobId === jobId) {
              setSelectedJobId(null)
              setLogText('')
            }
            void refetchJobs()
          }}
          onKillError={(message) => setError(message)}
          getJobTitle={(job) => `${job.model_name ?? ''} · ${job.benchmark_name ?? ''}`}
          killJob={(jobId) => api.deleteBenchmarkJob(jobId)}
          emptyMessage="No benchmark jobs yet."
          onExportSelected={handleExportSelected}
          exportSelectedLoading={exportingResults}
        />

        <Card title="Device occupancy">
          {!deviceStatus?.devices.length ? (
            <p className="text-ink-faint py-4 text-center text-sm">No devices reported.</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {deviceStatus.devices.map((item) => (
                <li
                  key={item.device_id}
                  className="flex justify-between gap-2 border border-line rounded-lg px-3 py-2"
                >
                  <span className="font-mono">{item.device_id}</span>
                  <span className="text-ink-muted text-right">
                    {item.running_job_id
                      ? `${item.running_job_kind ?? 'job'} ${item.running_job_id.slice(0, 8)}…`
                      : 'idle'}
                    {item.queued_jobs > 0 ? ` · ${item.queued_jobs} queued` : ''}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card title="Results matrix">
        <p className="text-sm text-ink-muted mb-3">
          Rows are datasheets (with any per-row filters attached, e.g.{' '}
          <code className="text-xs">edit_type=sub</code>). Columns are models. Values persist
          across runs; repeating the same model and datasheet appends as{' '}
          <code className="text-xs">original;new</code>.
        </p>
        <BenchmarkResultsTable
          table={resultsTable}
          displayMetric={displayMetric}
          onDisplayMetricChange={setDisplayMetric}
          onClear={handleClearResultsTable}
        />
      </Card>

      <Card title="Benchmark results">
        {!selectedJobId ? (
          <p className="text-ink-faint py-8 text-center">Select a job to view metrics and logs.</p>
        ) : (
          <div className="space-y-4">
            <div className="bg-canvas border border-line rounded-lg p-4 text-sm space-y-1">
              <p><span className="font-medium">Job ID:</span> {selectedJobId}</p>
              <p>
                <span className="font-medium">Status:</span>{' '}
                {statusLabel(jobStatus?.status ?? 'loading...', jobStatus?.queue_position)}
              </p>
              {jobStatus?.device_assigned && (
                <p>
                  <span className="font-medium">Device:</span> {jobStatus.device_assigned}
                </p>
              )}
              {jobStatus?.result?.n_samples != null && !jobStatus?.result?.skipped && (
                <p>
                  <span className="font-medium">Test samples:</span> {jobStatus.result.n_samples}
                </p>
              )}
              {jobStatus?.status === 'skipped' && (
                <p className="text-amber-800">
                  <span className="font-medium">Skipped:</span>{' '}
                  {jobStatus.result?.skip_reason ?? jobStatus.error ?? 'No evaluable test data.'}
                </p>
              )}
              {metrics && (
                <div className="pt-2 grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {Object.entries(metrics).map(([key, value]) => (
                    <div key={key} className="rounded border border-line bg-surface px-3 py-2">
                      <p className="text-xs text-ink-faint">{key}</p>
                      <p className="font-semibold text-ink">
                        {typeof value === 'number' ? value.toFixed(4) : String(value)}
                      </p>
                    </div>
                  ))}
                </div>
              )}
              {jobStatus?.error && jobStatus.status !== 'skipped' && (
                <p className="text-red-600">
                  <span className="font-medium">Error:</span> {jobStatus.error}
                </p>
              )}
            </div>

            <div>
              <h3 className="font-semibold text-ink mb-2">Execution log</h3>
              <pre
                ref={logRef}
                className="bg-canvas text-ink p-4 rounded-lg h-64 overflow-y-auto text-xs font-mono whitespace-pre-wrap"
              >
                {logText ||
                  (jobStatus?.status === 'queued' ||
                  jobStatus?.status === 'running' ||
                  jobStatus?.status === 'stopping'
                    ? 'Waiting for log output...'
                    : 'No log output yet.')}
              </pre>
            </div>
          </div>
        )}
      </Card>
    </div>
  )
}
