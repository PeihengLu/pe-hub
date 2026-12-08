import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from 'react-query'
import { CheckCircle2, Upload, XCircle } from 'lucide-react'
import clsx from 'clsx'
import Card from '@components/Card'
import LoadingSpinner from '@components/LoadingSpinner'
import ErrorAlert from '@components/ErrorAlert'
import FormFieldLabel from '@components/FormFieldLabel'
import AddModelInstructions from '@apps/ensemble/components/AddModelInstructions'
import { PLUGIN_FORM_HINTS } from '@apps/ensemble/config/pluginFormHints'
import api, {
  type PluginPromoteResponse,
  type PluginSummary,
  type PluginValidationCheck,
} from '@apps/ensemble/services/api'
import {
  ACTIVE_JOB_STATUSES,
  TERMINAL_JOB_STATUSES,
} from '@apps/ensemble/utils/jobStatus'

const inputClass =
  'w-full rounded-md border border-line-strong px-3 py-2 text-sm disabled:bg-surface-raised disabled:text-ink-faint'

const fieldLabelClass = 'text-sm font-medium text-ink-muted'

function FieldLabel({ children, hint }: { children: string; hint: string }) {
  return (
    <FormFieldLabel className={fieldLabelClass} hint={hint}>
      {children}
    </FormFieldLabel>
  )
}

const vendorConfirm =
  'The app packages a zip you can attach on GitHub. The website accepts the file, so the gh command is not required.'

async function downloadVendorZip(name: string, filename: string) {
  const response = await api.downloadVendorPackage(name)
  const url = URL.createObjectURL(response.data)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

function statusBadgeClass(status: string): string {
  switch (status) {
    case 'active':
      return 'bg-emerald-100 text-emerald-800 border-emerald-300'
    case 'rejected':
      return 'bg-red-100 text-red-800 border-red-300'
    case 'pending':
      return 'bg-amber-100 text-amber-900 border-amber-300'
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

interface AddModelPageProps {
  hideHeader?: boolean
}

export default function AddModelPage({ hideHeader = false }: AddModelPageProps) {
  const queryClient = useQueryClient()
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [promoteResult, setPromoteResult] = useState<PluginPromoteResponse | null>(null)
  const [selectedName, setSelectedName] = useState<string | null>(null)
  const [validationJobId, setValidationJobId] = useState<string | null>(null)
  const [logText, setLogText] = useState('')
  const logOffsetRef = useRef(0)
  const logRef = useRef<HTMLPreElement>(null)

  const [replaceExisting, setReplaceExisting] = useState(false)
  const [bundleZip, setBundleZip] = useState<File | null>(null)
  const [zipInputKey, setZipInputKey] = useState(0)

  const {
    data: plugins,
    isLoading: pluginsLoading,
    refetch: refetchPlugins,
  } = useQuery('plugins', () => api.listPlugins(), {
    select: (response) => response.data.plugins,
    refetchInterval: 5000,
  })

  const { data: pluginDetail, refetch: refetchPluginDetail } = useQuery(
    ['plugin-detail', selectedName],
    () => api.getPlugin(selectedName!),
    {
      enabled: Boolean(selectedName),
      select: (response) => response.data,
      refetchInterval: validationJobId ? 3000 : false,
    }
  )

  const { data: validationStatusResponse } = useQuery(
    ['plugin-validation-status', selectedName, validationJobId],
    () => api.getPluginValidationStatus(selectedName!, validationJobId!),
    {
      enabled: Boolean(selectedName && validationJobId),
      refetchInterval: (data) => {
        const status = data?.data?.status
        if (!status) return 2000
        return ACTIVE_JOB_STATUSES.has(status) ? 2000 : false
      },
      refetchIntervalInBackground: true,
    }
  )
  const validationJob = validationStatusResponse?.data

  useEffect(() => {
    if (!validationJobId || !validationJob?.status) return
    if (!TERMINAL_JOB_STATUSES.has(validationJob.status)) return
    void refetchPluginDetail()
    void refetchPlugins()
    void queryClient.invalidateQueries('models')
  }, [
    validationJobId,
    validationJob?.status,
    refetchPluginDetail,
    refetchPlugins,
    queryClient,
  ])

  useEffect(() => {
    if (!selectedName || !validationJobId) return undefined
    let cancelled = false
    setLogText('')
    logOffsetRef.current = 0

    const pollLogs = async () => {
      while (!cancelled) {
        try {
          const response = await api.getPluginValidationLogs(
            selectedName,
            validationJobId,
            logOffsetRef.current
          )
          if (response.data.log) {
            setLogText((prev) => prev + response.data.log)
            logOffsetRef.current = response.data.next_offset
          }
          const status = response.data.status
          if (TERMINAL_JOB_STATUSES.has(status)) break
        } catch {
          break
        }
        await new Promise((resolve) => setTimeout(resolve, 1500))
      }
    }

    void pollLogs()
    return () => {
      cancelled = true
    }
  }, [selectedName, validationJobId])

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [logText])

  const uploadMutation = useMutation(
    () => {
      if (!bundleZip) {
        throw new Error('Plugin zip bundle is required')
      }
      return api.uploadPlugin({
        upload_mode: 'bundle',
        replace_existing: replaceExisting,
        bundle_zip: bundleZip,
      })
    },
    {
      onSuccess: (response) => {
        setError(null)
        setSelectedName(response.data.name)
        setValidationJobId(null)
        setBundleZip(null)
        setZipInputKey((key) => key + 1)
        void refetchPlugins()
        void queryClient.invalidateQueries(['plugin-detail', response.data.name])
      },
      onError: (err) => setError(extractErrorMessage(err)),
    }
  )

  const validateMutation = useMutation(
    (pluginName: string) => api.validatePlugin(pluginName),
    {
      onSuccess: (response, pluginName) => {
        setError(null)
        setSelectedName(pluginName)
        setValidationJobId(response.data.job_id)
        setLogText('')
        logOffsetRef.current = 0
      },
      onError: (err) => setError(extractErrorMessage(err)),
    }
  )

  const activateMutation = useMutation(
    (pluginName: string) => api.activatePlugin(pluginName),
    {
      onSuccess: () => {
        setError(null)
        void refetchPlugins()
        void refetchPluginDetail()
        void queryClient.invalidateQueries('models')
      },
      onError: (err) => setError(extractErrorMessage(err)),
    }
  )

  const promoteMutation = useMutation(
    (pluginName: string) => api.promotePlugin(pluginName),
    {
      onSuccess: (response) => {
        setError(null)
        setPromoteResult(response.data)
        setNotice(response.data.message)
        void refetchPlugins()
        void refetchPluginDetail()
        void queryClient.invalidateQueries('models')
      },
      onError: (err) => setError(extractErrorMessage(err)),
    }
  )

  const deleteMutation = useMutation((pluginName: string) => api.deletePlugin(pluginName), {
    onSuccess: (_, pluginName) => {
      setError(null)
      if (selectedName === pluginName) {
        setSelectedName(null)
        setValidationJobId(null)
      }
      void refetchPlugins()
      void queryClient.invalidateQueries('models')
    },
    onError: (err) => setError(extractErrorMessage(err)),
  })

  const handleUpload = () => {
    if (!bundleZip) {
      setError('Plugin zip bundle is required')
      return
    }
    uploadMutation.mutate()
  }

  const validationReport =
    validationJob?.result?.validation_report ?? pluginDetail?.validation_report
  const validationPassed = Boolean(validationReport?.passed)
  const validationRunning =
    validationJobId &&
    validationJob?.status &&
    ACTIVE_JOB_STATUSES.has(validationJob.status)

  const canActivate =
    pluginDetail?.status !== 'active' &&
    validationPassed &&
    !validationRunning &&
    !validateMutation.isLoading

  return (
    <div className="space-y-6">
      {!hideHeader && (
        <div>
          <h2 className="text-2xl font-bold text-ink">Add New Model</h2>
          <p className="text-sm text-ink-muted mt-1">
            Upload a plugin zip, run validation, and activate it for Train and Benchmark.
          </p>
        </div>
      )}

      <AddModelInstructions />

      {error && <ErrorAlert message={error} onDismiss={() => setError(null)} />}
      {notice && (
        <div className="space-y-3 rounded-md border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900">
          <p>{notice}</p>
          {promoteResult?.submission_url && promoteResult.package_filename && (
            <div className="flex flex-wrap gap-2">
              <a
                href={promoteResult.submission_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center rounded-md bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-800"
              >
                Open GitHub submission
              </a>
              <button
                type="button"
                className="inline-flex items-center rounded-md border border-emerald-300 bg-white px-3 py-1.5 text-xs font-semibold text-emerald-900 hover:bg-emerald-100"
                onClick={() =>
                  void downloadVendorZip(
                    promoteResult.name,
                    promoteResult.package_filename as string,
                  )
                }
              >
                Download zip
              </button>
            </div>
          )}
        </div>
      )}

      <Card title="Installed plugins">
        {pluginsLoading ? (
          <LoadingSpinner />
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="border-b border-line text-left text-ink-faint">
                  <th className="py-2 pr-4">Name</th>
                  <th className="py-2 pr-4">Display</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Validation</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {(plugins ?? []).map((plugin: PluginSummary) => (
                  <tr
                    key={plugin.name}
                    className={clsx(
                      'border-b border-line hover:bg-canvas',
                      selectedName === plugin.name && 'bg-primary-50'
                    )}
                  >
                    <td className="py-3 pr-4 font-mono text-ink">{plugin.name}</td>
                    <td className="py-3 pr-4">{plugin.display_name}</td>
                    <td className="py-3 pr-4">
                      <span
                        className={clsx(
                          'inline-flex rounded-full border px-2 py-0.5 text-xs font-medium',
                          statusBadgeClass(plugin.status)
                        )}
                      >
                        {plugin.status}
                      </span>
                      {plugin.distribution === 'vendor' && (
                        <span className="ml-2 inline-flex rounded-full border border-line-strong bg-surface-raised px-2 py-0.5 text-xs font-medium text-ink-muted">
                          vendor
                        </span>
                      )}
                    </td>
                    <td className="py-3 pr-4">
                      {plugin.validation_passed == null
                        ? '—'
                        : plugin.validation_passed
                          ? 'Passed'
                          : 'Failed'}
                    </td>
                    <td className="py-3">
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          className="text-primary-700 hover:underline"
                          onClick={() => {
                            setSelectedName(plugin.name)
                            setValidationJobId(null)
                          }}
                        >
                          View
                        </button>
                        <button
                          type="button"
                          className="text-ink-muted hover:underline disabled:opacity-50"
                          disabled={validateMutation.isLoading}
                          onClick={() => validateMutation.mutate(plugin.name)}
                        >
                          Validate
                        </button>
                        <button
                          type="button"
                          className="text-emerald-700 hover:underline disabled:opacity-50"
                          disabled={
                            plugin.status === 'active' ||
                            plugin.validation_passed !== true ||
                            activateMutation.isLoading
                          }
                          onClick={() => activateMutation.mutate(plugin.name)}
                        >
                          Activate
                        </button>
                        <button
                          type="button"
                          className="text-ink-muted hover:underline disabled:opacity-50"
                          disabled={
                            promoteMutation.isLoading ||
                            plugin.status !== 'active' ||
                            plugin.distribution === 'vendor'
                          }
                          title={
                            plugin.distribution === 'vendor'
                              ? 'Already a vendor model under vendor/plugins/'
                              : 'Package this plugin as a vendor model'
                          }
                          onClick={() => {
                            const confirmed = window.confirm(
                              `Make ${plugin.name} a vendor model? ${vendorConfirm}`
                            )
                            if (confirmed) promoteMutation.mutate(plugin.name)
                          }}
                        >
                          Make vendor
                        </button>
                        <button
                          type="button"
                          className="text-red-700 hover:underline disabled:opacity-50"
                          disabled={deleteMutation.isLoading || plugin.distribution === 'vendor'}
                          onClick={() => deleteMutation.mutate(plugin.name)}
                        >
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
                {!plugins?.length && (
                  <tr>
                    <td colSpan={5} className="py-6 text-center text-ink-faint">
                      No plugins yet. Upload one below.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {selectedName && pluginDetail && (
        <Card title={`Plugin: ${selectedName}`}>
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <span
                className={clsx(
                  'inline-flex rounded-full border px-2 py-0.5 text-xs font-medium',
                  statusBadgeClass(pluginDetail.status)
                )}
              >
                {pluginDetail.status}
              </span>
              {pluginDetail.distribution === 'vendor' && (
                <span className="inline-flex rounded-full border border-line-strong bg-surface-raised px-2 py-0.5 text-xs font-medium text-ink-muted">
                  vendor
                </span>
              )}
              {validationRunning && (
                <span className="text-sm text-amber-800">Validation in progress…</span>
              )}
              {validationJob?.status && (
                <span className="text-sm text-ink-muted">
                  Job {validationJobId}: {validationJob.status}
                </span>
              )}
            </div>

            {validationReport && (
              <div>
                <h3 className="text-sm font-semibold text-ink mb-2">Validation report</h3>
                <ul className="space-y-1">
                  {validationReport.checks.map((check: PluginValidationCheck) => (
                    <li
                      key={check.id}
                      className={clsx(
                        'flex items-start gap-2 rounded-md border px-3 py-2 text-sm',
                        check.passed
                          ? 'border-emerald-200 bg-emerald-50'
                          : 'border-red-300 bg-red-50'
                      )}
                    >
                      {check.passed ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                      ) : (
                        <XCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
                      )}
                      <div>
                        <span className="font-medium">{check.id}</span>
                        <span className="text-ink-muted"> — {check.detail}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {(logText || validationRunning) && (
              <div>
                <h3 className="text-sm font-semibold text-ink mb-2">Validation log</h3>
                <pre
                  ref={logRef}
                  className="max-h-64 overflow-auto rounded-md bg-canvas text-ink p-3 text-xs font-mono"
                >
                  {logText || 'Waiting for log output…'}
                </pre>
              </div>
            )}

            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                className="rounded-md bg-primary-600 px-4 py-2 text-sm font-medium text-header hover:bg-primary-700 disabled:opacity-50"
                disabled={validateMutation.isLoading || Boolean(validationRunning)}
                onClick={() => validateMutation.mutate(selectedName)}
              >
                Run validation
              </button>
              <button
                type="button"
                className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
                disabled={!canActivate || activateMutation.isLoading}
                onClick={() => activateMutation.mutate(selectedName)}
              >
                Activate plugin
              </button>
              <button
                type="button"
                className="rounded-md border border-line-strong bg-surface px-4 py-2 text-sm font-medium text-ink hover:bg-canvas disabled:opacity-50"
                disabled={
                  promoteMutation.isLoading ||
                  pluginDetail.status !== 'active' ||
                  pluginDetail.distribution === 'vendor'
                }
                onClick={() => {
                  const confirmed = window.confirm(
                    `Make ${selectedName} a vendor model? ${vendorConfirm}`
                  )
                  if (confirmed) promoteMutation.mutate(selectedName)
                }}
              >
                Make vendor
              </button>
            </div>
          </div>
        </Card>
      )}

      <Card title="Upload plugin zip">
        <div className="space-y-4">
          <label className="block">
            <FieldLabel hint={PLUGIN_FORM_HINTS.bundleZip}>Plugin zip</FieldLabel>
            <input
              key={zipInputKey}
              type="file"
              accept=".zip"
              className={inputClass}
              onChange={(e) => setBundleZip(e.target.files?.[0] ?? null)}
            />
          </label>
          <p className="text-xs text-ink-faint">
            Zip must contain <code className="bg-surface-raised px-1 rounded">manifest.yaml</code>,{' '}
            <code className="bg-surface-raised px-1 rounded">convert.py</code>,{' '}
            <code className="bg-surface-raised px-1 rounded">wrapper.py</code>, and optional{' '}
            <code className="bg-surface-raised px-1 rounded">weights/&lt;id&gt;/</code>. Name comes from{' '}
            <code className="bg-surface-raised px-1 rounded">manifest.name</code>.
          </p>

          <label className="flex items-center gap-2 text-sm text-ink-muted">
            <input
              type="checkbox"
              checked={replaceExisting}
              onChange={(e) => setReplaceExisting(e.target.checked)}
            />
            <FieldLabel hint={PLUGIN_FORM_HINTS.replaceExisting}>
              Replace existing pending/rejected plugin with same name
            </FieldLabel>
          </label>

          <button
            type="button"
            className="inline-flex items-center gap-2 rounded-md bg-primary-600 px-4 py-2 text-sm font-medium text-ink hover:bg-primary-700 disabled:opacity-50"
            disabled={uploadMutation.isLoading || !bundleZip}
            onClick={handleUpload}
          >
            <Upload className="w-4 h-4" />
            {uploadMutation.isLoading ? 'Uploading…' : 'Upload plugin'}
          </button>
        </div>
      </Card>
    </div>
  )
}
