import { useState } from 'react'
import { useQuery } from 'react-query'
import Card from '@components/Card'
import LoadingSpinner from '@components/LoadingSpinner'
import ErrorAlert from '@components/ErrorAlert'
import peDbApi from '@apps/database/services/peDbApi'
import StatisticsCharts from '@apps/database/components/StatisticsCharts'
import { useCatalogFilterOptions } from '@/hooks/useCatalogFilterOptions'

type Tab = 'studies' | 'datasets' | 'datasheets'

export default function CatalogPage() {
  const [tab, setTab] = useState<Tab>('studies')
  const [studyFilter, setStudyFilter] = useState('')
  const { optionsByAttribute, isLoading: catalogOptionsLoading } = useCatalogFilterOptions()
  const studyOptions = optionsByAttribute.study ?? []

  const statsQuery = useQuery('pe-db-statistics', () => peDbApi.getStatistics(), {
    select: (r) => r.data,
  })

  const studiesQuery = useQuery('pe-db-studies', () => peDbApi.listStudies(), {
    enabled: tab === 'studies',
    select: (r) => r.data,
  })

  const datasetsQuery = useQuery(
    ['pe-db-datasets', studyFilter],
    () => peDbApi.listDatasets(studyFilter || undefined),
    {
      enabled: tab === 'datasets',
      select: (r) => r.data,
    }
  )

  const datasheetsQuery = useQuery(
    ['pe-db-datasheets', studyFilter],
    () => peDbApi.listDatasheets(studyFilter || undefined),
    {
      enabled: tab === 'datasheets',
      select: (r) => r.data,
    }
  )

  const tableQuery =
    tab === 'studies' ? studiesQuery : tab === 'datasets' ? datasetsQuery : datasheetsQuery

  const tabs: { id: Tab; label: string }[] = [
    { id: 'studies', label: 'Studies' },
    { id: 'datasets', label: 'Datasets' },
    { id: 'datasheets', label: 'Datasheets' },
  ]

  return (
    <div className="space-y-6">
      <Card title="PE Database Catalog">
        <p className="text-ink-muted text-sm">
          Summary statistics for the catalog, then browse studies, datasets, and
          datasheets. Use the study filter when exploring a specific study.
        </p>
      </Card>

      {statsQuery.isLoading && <LoadingSpinner message="Loading statistics…" />}

      {statsQuery.isError && (
        <ErrorAlert
          message={
            (statsQuery.error as { response?: { data?: { detail?: string } } })
              ?.response?.data?.detail || 'Failed to load statistics'
          }
        />
      )}

      {statsQuery.data && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <StatCard label="Total entries" value={statsQuery.data.total_entries} />
            <StatCard label="Studies" value={statsQuery.data.total_studies} />
          </div>
          <StatisticsCharts stats={statsQuery.data} />
        </div>
      )}

      <div className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap gap-2">
            {tabs.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                  tab === t.id
                    ? 'bg-primary-600 text-header'
                    : 'bg-surface text-ink-muted border border-line hover:bg-canvas'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {(tab === 'datasets' || tab === 'datasheets') && (
            <div>
              <label className="block text-sm font-medium text-ink-muted mb-1">
                Study filter (optional)
              </label>
              <select
                value={studyFilter}
                onChange={(e) => setStudyFilter(e.target.value)}
                disabled={catalogOptionsLoading}
                className="w-full max-w-xs px-3 py-2 border border-line-strong rounded-lg text-sm bg-surface disabled:bg-surface-raised"
              >
                <option value="">All studies</option>
                {studyOptions.map((study) => (
                  <option key={study} value={study}>
                    {study}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {tableQuery.isLoading && <LoadingSpinner message="Loading catalog…" />}

        {tableQuery.isError && (
          <ErrorAlert
            message={
              (tableQuery.error as { response?: { data?: { detail?: string } } })
                ?.response?.data?.detail || 'Failed to load catalog data'
            }
          />
        )}

        {tab === 'studies' && studiesQuery.data && (
          <DataTable
            headers={['ID', 'Name', 'Published', 'Authors']}
            rows={studiesQuery.data.map((s) => [
              String(s.id),
              s.name,
              s.publication_date ?? '—',
              s.authors ?? '—',
            ])}
          />
        )}

        {tab === 'datasets' && datasetsQuery.data && (
          <DataTable
            headers={['ID', 'Study', 'Name', 'Standardizable']}
            rows={datasetsQuery.data.map((d) => [
              String(d.id),
              d.study_name ?? '—',
              d.name,
              d.standardizable ? 'yes' : 'no',
            ])}
          />
        )}

        {tab === 'datasheets' && datasheetsQuery.data && (
          <DataTable
            headers={['ID', 'Study', 'Dataset', 'Cell line', 'PE system', 'Harvest (h)', 'Samples']}
            rows={datasheetsQuery.data.map((d) => [
              String(d.id),
              d.study_name ?? '—',
              d.dataset_name ?? '—',
              d.cell_line,
              d.pe_system,
              d.harvest_time_hours != null ? String(d.harvest_time_hours) : '—',
              String(d.num_samples),
            ])}
          />
        )}
      </div>
    </div>
  )
}

function StatCard({ label, value }: { label: string; value: number }) {
  return (
    <div className="bg-surface rounded-xl border border-line p-6 shadow-sm">
      <p className="text-sm text-ink-faint">{label}</p>
      <p className="text-3xl font-bold text-ink mt-1">{value.toLocaleString()}</p>
    </div>
  )
}

function DataTable({
  headers,
  rows,
}: {
  headers: string[]
  rows: string[][]
}) {
  if (rows.length === 0) {
    return (
      <p className="text-ink-faint text-sm py-8 text-center bg-surface rounded-xl border border-line">
        No records found.
      </p>
    )
  }

  return (
    <div className="overflow-x-auto bg-surface rounded-xl border border-line shadow-sm">
      <table className="min-w-full text-sm">
        <thead>
          <tr className="border-b border-line bg-canvas">
            {headers.map((h) => (
              <th
                key={h}
                className="text-left px-4 py-3 font-semibold text-ink-muted"
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-b border-line last:border-0">
              {row.map((cell, j) => (
                <td key={j} className="px-4 py-2.5 text-ink">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
