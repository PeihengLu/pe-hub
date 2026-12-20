import { useCallback, useEffect, useMemo, useState } from 'react'
import { Download, FolderOpen, RefreshCw, Settings } from 'lucide-react'
import Card from '@components/Card'
import CopyCliButton from '@apps/ensemble/components/CopyCliButton'
import LocalRunPanel from '@apps/ensemble/components/LocalRunPanel'
import ExperimentFigures from '@apps/ensemble/components/ExperimentFigures'
import ExperimentRunTable from '@apps/ensemble/components/ExperimentRunTable'
import { useDesktopContext } from '@components/DesktopSetupGate'
import { listSyncedBenchmarks, openExperimentsDir } from '@config/desktop'
import {
  ARC_PROTOCOL,
  CONDITIONS,
  MODELS,
  SCRATCH_MODEL_IDS,
  conditionGroups,
  protocolSummary,
  splitSumsToOne,
  type ProtocolSpec,
} from '@apps/ensemble/experiments/catalog'
import type { ExperimentSpec } from '@apps/ensemble/experiments/matrix'
import {
  DESIGN_STORAGE_KEY,
  arcProtocolCopy,
  loadSavedDesigns,
  type SavedDesign,
} from '@apps/ensemble/experiments/storage'
import {
  buildBenchmarkRsyncCommand,
  buildBenchmarkRunScript,
  downloadTextFile,
  parseSyncedBenchmarkFile,
  slugifyBenchmarkName,
  type BenchmarkRunMode,
} from '@apps/ensemble/utils/benchmarkScript'

const ARC_ID = 'arc-scratch-holdout3'
const DRAFT_ID = 'draft'

const inputClass =
  'w-full rounded-md border border-line-strong bg-surface px-3 py-2 text-sm text-ink'

const RECORDED_SPEC: ExperimentSpec = {
  id: ARC_ID,
  name: 'from-scratch_holdout-3',
  modelIds: [...SCRATCH_MODEL_IDS],
  conditionIds: CONDITIONS.map((condition) => condition.id),
  protocol: ARC_PROTOCOL,
  source: 'recorded',
}

function toggleId(ids: string[], id: string): string[] {
  return ids.includes(id) ? ids.filter((item) => item !== id) : [...ids, id]
}

function designToSpec(design: SavedDesign): ExperimentSpec {
  return { ...design, source: 'saved' }
}

export default function ExperimentsPage() {
  const { isDesktop, status: desktopStatus, openSettings } = useDesktopContext()
  const [name, setName] = useState('')
  const [modelIds, setModelIds] = useState<string[]>([...SCRATCH_MODEL_IDS])
  const [conditionIds, setConditionIds] = useState<string[]>(
    CONDITIONS.map((condition) => condition.id)
  )
  const [protocol, setProtocol] = useState<ProtocolSpec>(arcProtocolCopy)
  const [saved, setSaved] = useState<SavedDesign[]>(() => loadSavedDesigns())
  const [syncedSpecs, setSyncedSpecs] = useState<ExperimentSpec[]>([])
  const [syncLoading, setSyncLoading] = useState(false)
  const [syncError, setSyncError] = useState<string | null>(null)
  const [selectedIds, setSelectedIds] = useState<string[]>([ARC_ID])
  const [inspectId, setInspectId] = useState(ARC_ID)
  const [notice, setNotice] = useState<string | null>(null)

  const [runMode, setRunMode] = useState<BenchmarkRunMode>('local')
  const [manualExperimentsDir, setManualExperimentsDir] = useState('./experiments')
  const [remoteHost, setRemoteHost] = useState('user@htc-login.arc.ox.ac.uk')
  const [remoteResultsDir, setRemoteResultsDir] = useState('')

  const experimentsDir = isDesktop
    ? desktopStatus?.experimentsDir || manualExperimentsDir
    : manualExperimentsDir

  const loadSyncedResults = useCallback(async () => {
    if (!isDesktop) return
    setSyncLoading(true)
    setSyncError(null)
    try {
      const files = await listSyncedBenchmarks()
      const parsed = files
        .map(parseSyncedBenchmarkFile)
        .filter((spec): spec is ExperimentSpec => spec !== null)
      setSyncedSpecs(parsed)
    } catch (err) {
      setSyncError(err instanceof Error ? err.message : String(err))
    } finally {
      setSyncLoading(false)
    }
  }, [isDesktop])

  useEffect(() => {
    void loadSyncedResults()
  }, [loadSyncedResults, desktopStatus?.experimentsDir])

  useEffect(() => {
    localStorage.setItem(DESIGN_STORAGE_KEY, JSON.stringify(saved))
  }, [saved])

  const draft = useMemo<ExperimentSpec>(
    () => ({
      id: DRAFT_ID,
      name: name.trim() || 'Unsaved design',
      modelIds,
      conditionIds,
      protocol,
      source: 'draft',
    }),
    [name, modelIds, conditionIds, protocol]
  )

  const savedSpecs = useMemo(() => saved.map(designToSpec), [saved])
  const recorded = useMemo(
    () => [RECORDED_SPEC, ...syncedSpecs, ...savedSpecs],
    [syncedSpecs, savedSpecs]
  )
  const inspected =
    [RECORDED_SPEC, draft, ...syncedSpecs, ...savedSpecs].find(
      (spec) => spec.id === inspectId
    ) ?? RECORDED_SPEC
  const plotted = recorded.filter((spec) => selectedIds.includes(spec.id))
  const groups = conditionGroups(CONDITIONS.map((condition) => condition.id))
  const jobs =
    modelIds.length * conditionIds.length * Math.max(0, Math.round(protocol.nSeeds))
  const splitOk = splitSumsToOne(protocol)
  const canExportScript = modelIds.length > 0 && conditionIds.length > 0 && splitOk

  const scriptText = useMemo(
    () =>
      buildBenchmarkRunScript({
        name: name.trim() || 'custom-benchmark',
        modelIds,
        conditionIds,
        protocol,
        mode: runMode,
        experimentsDir,
        remoteHost,
        remoteResultsDir: remoteResultsDir.trim() || undefined,
        scriptsRoot:
          isDesktop && runMode === 'local' ? desktopStatus?.scriptsRoot ?? undefined : undefined,
      }),
    [
      name,
      modelIds,
      conditionIds,
      protocol,
      runMode,
      experimentsDir,
      remoteHost,
      remoteResultsDir,
      isDesktop,
      desktopStatus?.scriptsRoot,
    ]
  )

  const rsyncCommand = useMemo(
    () =>
      buildBenchmarkRsyncCommand({
        name: name.trim() || 'custom-benchmark',
        experimentsDir,
        remoteHost,
        remoteResultsDir: remoteResultsDir.trim() || undefined,
      }),
    [name, experimentsDir, remoteHost, remoteResultsDir]
  )

  const setNumber = (key: keyof ProtocolSpec, value: number) => {
    if (!Number.isFinite(value)) return
    setProtocol((current) => ({ ...current, [key]: value }))
  }

  const applyArcPreset = () => {
    setName('')
    setModelIds([...SCRATCH_MODEL_IDS])
    setConditionIds(CONDITIONS.map((condition) => condition.id))
    setProtocol(arcProtocolCopy())
    setNotice(null)
  }

  const saveDesign = () => {
    const trimmed = name.trim()
    if (!trimmed || modelIds.length === 0 || conditionIds.length === 0 || !splitOk) return
    const design: SavedDesign = {
      id: `design-${Date.now().toString(36)}`,
      name: trimmed,
      modelIds: [...modelIds],
      conditionIds: [...conditionIds],
      protocol: { ...protocol },
    }
    setSaved((current) => [...current, design])
    setSelectedIds((current) => (current.includes(design.id) ? current : [...current, design.id]))
    setInspectId(design.id)
    setNotice(`Saved "${trimmed}". It is selected in Results.`)
  }

  const removeDesign = (id: string) => {
    setSaved((current) => current.filter((design) => design.id !== id))
    setSelectedIds((current) => current.filter((item) => item !== id))
    if (inspectId === id) setInspectId(ARC_ID)
  }

  const handleDownloadScript = () => {
    if (!canExportScript) return
    const slug = slugifyBenchmarkName(name.trim() || 'custom-benchmark')
    downloadTextFile(`${slug}_${runMode}.sh`, scriptText)
  }

  return (
    <div className="space-y-6">
      <Card title="Benchmark">
        <p className="text-ink-muted">
          Compare models on one matrix: several models, the same datasheets, and one holdout
          protocol. Design large-scale benchmark scripts to run locally or on a cluster,
          rsync results into your configured experiments directory, and inspect test
          correlations and per-seed hyperparameters below.
        </p>
      </Card>

      <Card title="Design Large-Scale Benchmark">
        <div className="min-w-0 space-y-5">
          <label className="block text-sm text-ink-muted max-w-md">
            Name
            <input
              className={`${inputClass} mt-1`}
              value={name}
              placeholder="New benchmark"
              onChange={(event) => setName(event.target.value)}
            />
          </label>

          <fieldset>
            <legend className="text-sm font-medium text-ink-muted mb-2">Models</legend>
            <div className="flex flex-wrap gap-2">
              {MODELS.map((model) => {
                const on = modelIds.includes(model.id)
                return (
                  <button
                    key={model.id}
                    type="button"
                    aria-pressed={on}
                    onClick={() => setModelIds((current) => toggleId(current, model.id))}
                    className={`px-3 py-1.5 rounded-lg border text-sm font-medium ${
                      on
                        ? 'bg-primary-600 border-primary-600 text-header'
                        : 'border-line-strong text-ink-muted hover:bg-canvas'
                    }`}
                  >
                    {model.label}
                  </button>
                )
              })}
            </div>
            <p className="text-xs text-ink-faint mt-2">
              OptiPrime is a dataset in this matrix. It has no from-scratch search space.
              crispAIPE can be included in a design; its metrics are not in this results table.
            </p>
          </fieldset>

          <fieldset>
            <legend className="text-sm font-medium text-ink-muted mb-2">Conditions</legend>
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {groups.map((group) => {
                const ids = group.conditions.map((condition) => condition.id)
                const selectedCount = ids.filter((id) => conditionIds.includes(id)).length
                return (
                  <div key={group.group} className="rounded-lg border border-line p-3">
                    <label className="flex items-center gap-2 text-sm font-semibold text-ink">
                      <input
                        type="checkbox"
                        checked={selectedCount === ids.length}
                        ref={(node) => {
                          if (node) node.indeterminate = selectedCount > 0 && selectedCount < ids.length
                        }}
                        onChange={() => {
                          setConditionIds((current) => {
                            if (selectedCount === ids.length) {
                              return current.filter((id) => !ids.includes(id))
                            }
                            return [...new Set([...current, ...ids])]
                          })
                        }}
                      />
                      <span
                        className="inline-block w-2.5 h-2.5 rounded-sm"
                        style={{ background: group.color }}
                      />
                      {group.group}
                    </label>
                    <ul className="mt-2 space-y-1 pl-6">
                      {group.conditions.map((condition) => (
                        <li key={condition.id}>
                          <label className="flex items-center gap-2 text-sm text-ink-muted">
                            <input
                              type="checkbox"
                              checked={conditionIds.includes(condition.id)}
                              onChange={() =>
                                setConditionIds((current) => toggleId(current, condition.id))
                              }
                            />
                            {condition.column}
                          </label>
                        </li>
                      ))}
                    </ul>
                  </div>
                )
              })}
            </div>
          </fieldset>

          <fieldset>
            <legend className="text-sm font-medium text-ink-muted mb-2">
              Protocol · locus-grouped holdout
            </legend>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <NumberField
                label="Train fraction"
                value={protocol.trainPct}
                step={0.05}
                min={0}
                max={1}
                onChange={(value) => setNumber('trainPct', value)}
              />
              <NumberField
                label="Validation fraction"
                value={protocol.valPct}
                step={0.05}
                min={0}
                max={1}
                onChange={(value) => setNumber('valPct', value)}
              />
              <NumberField
                label="Test fraction"
                value={protocol.testPct}
                step={0.05}
                min={0}
                max={1}
                onChange={(value) => setNumber('testPct', value)}
              />
              <NumberField
                label="Base seed"
                value={protocol.baseSeed}
                step={1}
                min={0}
                onChange={(value) => setNumber('baseSeed', value)}
              />
              <NumberField
                label="Seeds"
                value={protocol.nSeeds}
                step={1}
                min={1}
                max={12}
                onChange={(value) => setNumber('nSeeds', value)}
              />
              <NumberField
                label="Optuna trials / seed"
                value={protocol.nTrials}
                step={1}
                min={1}
                max={200}
                onChange={(value) => setNumber('nTrials', value)}
              />
              <label className="flex items-end gap-2 text-sm text-ink pb-2">
                <input
                  type="checkbox"
                  checked={protocol.loadPretrained}
                  onChange={(event) =>
                    setProtocol((current) => ({
                      ...current,
                      loadPretrained: event.target.checked,
                    }))
                  }
                />
                Load pretrained weights
              </label>
            </div>
            {!splitOk && (
              <p className="text-sm text-amber-800 mt-2">
                Train, validation, and test fractions need to sum to 1.
              </p>
            )}
          </fieldset>

          <fieldset className="min-w-0 rounded-lg border border-line bg-canvas p-4 space-y-4">
            <legend className="text-sm font-semibold text-ink px-1">
              Execution &amp; Result Sync
            </legend>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => setRunMode('local')}
                className={`px-3 py-1.5 rounded-lg border text-sm font-medium ${
                  runMode === 'local'
                    ? 'bg-primary-600 border-primary-600 text-header'
                    : 'border-line-strong text-ink-muted hover:bg-surface'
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
                    : 'border-line-strong text-ink-muted hover:bg-surface'
                }`}
              >
                Cluster (SLURM) + rsync
              </button>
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
                <div className="rounded-md border border-line bg-surface px-3 py-2 font-mono text-xs text-ink break-all">
                  {experimentsDir}
                </div>
              ) : (
                <input
                  type="text"
                  className={`${inputClass} font-mono text-xs`}
                  value={manualExperimentsDir}
                  onChange={(event) => setManualExperimentsDir(event.target.value)}
                  placeholder="./experiments"
                />
              )}
            </div>

            {runMode === 'cluster' && (
              <div className="grid gap-3 md:grid-cols-2">
                <label className="block text-xs text-ink-muted">
                  Remote SSH host
                  <input
                    type="text"
                    className={`${inputClass} mt-1 font-mono text-xs`}
                    value={remoteHost}
                    onChange={(event) => setRemoteHost(event.target.value)}
                    placeholder="user@cluster.example.edu"
                  />
                </label>
                <label className="block text-xs text-ink-muted">
                  Remote results directory (optional)
                  <input
                    type="text"
                    className={`${inputClass} mt-1 font-mono text-xs`}
                    value={remoteResultsDir}
                    onChange={(event) => setRemoteResultsDir(event.target.value)}
                    placeholder={`$DATA/pe-hub/scripts/experiments/scratch-benchmark/results/${slugifyBenchmarkName(name || 'custom-benchmark')}`}
                  />
                </label>
              </div>
            )}

            <div className="min-w-0 space-y-2">
              <div className="text-xs font-medium text-ink-muted">
                Generated {runMode === 'local' ? 'local run' : 'cluster submission'} script
              </div>
              <pre className="max-h-52 w-full min-w-0 overflow-auto whitespace-pre-wrap break-all rounded-md border border-line bg-surface p-3 font-mono text-xs text-ink">
                {scriptText}
              </pre>
            </div>

            {runMode === 'cluster' && (
              <div className="space-y-2">
                <div className="text-xs font-medium text-ink-muted">
                  Rsync results back to PE Hub
                </div>
                <pre className="w-full min-w-0 overflow-auto whitespace-pre-wrap break-all rounded-md border border-line bg-surface p-3 font-mono text-xs text-ink">
                  {rsyncCommand}
                </pre>
              </div>
            )}

            <LocalRunPanel
              isDesktop={isDesktop}
              envReady={Boolean(desktopStatus?.envReady)}
              runMode={runMode}
              experimentsDir={experimentsDir}
              slug={slugifyBenchmarkName(name || 'custom-benchmark')}
              scriptsRoot={desktopStatus?.scriptsRoot ?? null}
              needsScripts
              canStart={canExportScript}
              getScript={() => scriptText}
              onFinished={() => void loadSyncedResults()}
            />

            <div className="flex flex-wrap gap-2">
              <CopyCliButton
                getText={() => scriptText}
                disabled={!canExportScript}
                label="Copy script"
                className="!w-auto text-sm py-2 px-3"
              />
              <button
                type="button"
                disabled={!canExportScript}
                onClick={handleDownloadScript}
                className="inline-flex items-center gap-2 rounded-lg border border-line bg-surface hover:bg-surface-raised disabled:opacity-50 text-ink font-semibold py-2 px-3 text-sm"
              >
                <Download className="w-4 h-4" />
                Download .sh
              </button>
              {runMode === 'cluster' && (
                <CopyCliButton
                  getText={() => rsyncCommand}
                  disabled={!canExportScript}
                  label="Copy rsync"
                  className="!w-auto text-sm py-2 px-3"
                />
              )}
            </div>
          </fieldset>

          <p className="text-sm text-ink">
            {modelIds.length} models × {conditionIds.length} conditions ×{' '}
            {Math.round(protocol.nSeeds)} seeds = {jobs} runs.
            <span className="text-ink-muted"> {protocolSummary(protocol)}</span>
          </p>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={applyArcPreset}
              className="px-3 py-2 rounded-lg border border-line-strong text-sm font-medium text-ink-muted hover:bg-canvas"
            >
              Reset
            </button>
            <button
              type="button"
              onClick={() => setInspectId(DRAFT_ID)}
              className="px-3 py-2 rounded-lg border border-line-strong text-sm font-medium text-ink-muted hover:bg-canvas"
            >
              Show these runs
            </button>
            <button
              type="button"
              onClick={saveDesign}
              disabled={!name.trim() || modelIds.length === 0 || conditionIds.length === 0 || !splitOk}
              className="px-3 py-2 rounded-lg bg-primary-600 text-sm font-semibold text-header hover:bg-primary-700 disabled:bg-surface-raised disabled:text-ink-faint"
            >
              Save design
            </button>
          </div>
          {notice && <p className="text-sm text-emerald-800">{notice}</p>}
        </div>
      </Card>

      <Card title="Results">
        <div className="space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <p className="text-sm text-ink-muted flex-1">
              Choose which benchmarks to plot. <code>from-scratch_holdout-3</code> is the
              finished reference matrix (mean ± s.d. over three seeds). Click a cell to read
              that run's conditions and hyperparameters. Synced JSON/CSV results in your
              experiments directory appear here automatically.
            </p>
            {isDesktop && (
              <button
                type="button"
                disabled={syncLoading}
                onClick={() => void loadSyncedResults()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-line-strong bg-surface px-3 py-1.5 text-xs font-medium text-ink hover:bg-canvas disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${syncLoading ? 'animate-spin' : ''}`} />
                Refresh synced
              </button>
            )}
          </div>
          {syncError && (
            <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2">
              {syncError}
            </p>
          )}
          <ul className="space-y-2">
            {recorded.map((spec) => (
              <li key={spec.id} className="flex flex-wrap items-center gap-3">
                <label className="flex items-center gap-2 text-sm text-ink">
                  <input
                    type="checkbox"
                    checked={selectedIds.includes(spec.id)}
                    onChange={() => setSelectedIds((current) => toggleId(current, spec.id))}
                  />
                  {spec.name}
                  {spec.source === 'saved' && (
                    <span className="text-xs text-ink-faint">saved</span>
                  )}
                  {spec.source === 'synced' && (
                    <span className="inline-flex rounded-full border border-emerald-300 bg-emerald-50 px-2 py-0.5 text-xs font-medium text-emerald-800">
                      synced
                    </span>
                  )}
                </label>
                {spec.source === 'saved' && (
                  <button
                    type="button"
                    onClick={() => removeDesign(spec.id)}
                    className="text-xs text-ink-faint hover:text-ink"
                  >
                    Remove
                  </button>
                )}
              </li>
            ))}
          </ul>
          {plotted.length === 0 ? (
            <p className="text-sm text-ink-muted py-6 text-center">
              Select a benchmark to plot its test correlations.
            </p>
          ) : (
            plotted.map((spec) => <ExperimentFigures key={spec.id} spec={spec} />)
          )}
        </div>
      </Card>

      <Card title="Runs">
        <div className="space-y-4">
          <label className="block text-sm text-ink-muted max-w-md">
            Benchmark
            <select
              className={`${inputClass} mt-1`}
              value={inspected.id}
              onChange={(event) => setInspectId(event.target.value)}
            >
              {[
                RECORDED_SPEC,
                ...(inspectId === DRAFT_ID ? [draft] : []),
                ...syncedSpecs,
                ...savedSpecs,
              ].map((spec) => (
                <option key={spec.id} value={spec.id}>
                  {spec.source === 'draft' ? 'Current design' : spec.name}
                </option>
              ))}
            </select>
          </label>
          <ExperimentRunTable spec={inspected} />
        </div>
      </Card>
    </div>
  )
}

function NumberField({
  label,
  value,
  onChange,
  step,
  min,
  max,
}: {
  label: string
  value: number
  onChange: (value: number) => void
  step: number
  min?: number
  max?: number
}) {
  return (
    <label className="block text-sm text-ink-muted">
      {label}
      <input
        type="number"
        className={`${inputClass} mt-1`}
        value={value}
        step={step}
        min={min}
        max={max}
        onChange={(event) => onChange(event.target.valueAsNumber)}
      />
    </label>
  )
}
