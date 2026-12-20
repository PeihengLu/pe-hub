import { Database, FlaskConical, ExternalLink, FileUp } from 'lucide-react'
import Card from '@components/Card'
import ServiceGate from '@components/ServiceGate'
import AddModelPage from '@apps/ensemble/pages/AddModelPage'
import type { HomePageId } from '@components/HubNavbar'
import { SERVICES, serviceBaseUrl, serviceDocsUrl } from '@config/services'
import { useServiceHealth } from '@context/ServiceHealthProvider'

export default function HomePage({ page }: { page: Exclude<HomePageId, 'docs'> }) {
  if (page === 'add-data') return <AddDataPanel />
  if (page === 'add-model') return <AddModelPanel />
  return <OverviewPanel />
}

function OverviewPanel() {
  const { health } = useServiceHealth()

  const cards = [
    {
      id: 'pe-db' as const,
      icon: Database,
      title: SERVICES['pe-db'].name,
      description: SERVICES['pe-db'].description,
    },
    {
      id: 'pe-ensemble' as const,
      icon: FlaskConical,
      title: SERVICES['pe-ensemble'].name,
      description: SERVICES['pe-ensemble'].description,
    },
  ]

  return (
    <div className="space-y-8">
      <div className="space-y-6">
        <Card title="Welcome to PE Hub">
          <p className="text-ink-muted">
            A single interface for the PE Database catalog and the PE Ensemble
            prediction stack. Each section talks to its own FastAPI backend; status
            indicators in the nav show whether each service is up.
          </p>
          <p className="text-ink-muted mt-3 text-sm">
            Quick start from the repo root:{' '}
            <code className="bg-surface-raised px-1.5 py-0.5 rounded text-xs">
              ./scripts/start-all.sh --install
            </code>
          </p>
        </Card>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {cards.map(({ id, icon: Icon, title, description }) => {
            const state = health[id]
            const up = state.status === 'up'
            return (
              <div
                key={id}
                className="bg-surface rounded-xl shadow-sm border border-line p-6"
              >
                <div className="flex items-start justify-between gap-4">
                  <Icon className="w-10 h-10 text-primary-600 flex-shrink-0" />
                  <span
                    className={`text-xs font-medium px-2 py-1 rounded-full ${
                      up
                        ? 'bg-emerald-100 text-emerald-800'
                        : state.status === 'checking'
                          ? 'bg-amber-100 text-amber-800'
                          : 'bg-red-100 text-red-800'
                    }`}
                  >
                    {up ? 'Online' : state.status === 'checking' ? 'Checking…' : 'Offline'}
                  </span>
                </div>
                <h3 className="text-lg font-semibold text-ink mt-4">{title}</h3>
                <p className="text-ink-muted text-sm mt-2">{description}</p>
                <p className="text-xs text-ink-faint mt-3 font-mono">
                  {serviceBaseUrl(id)}
                </p>
                <a
                  href={serviceDocsUrl(id)}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-sm text-primary-600 hover:text-primary-700 mt-4 font-medium"
                >
                  API documentation
                  <ExternalLink className="w-3.5 h-3.5" />
                </a>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

function AddDataPanel() {
  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-2xl font-bold text-ink">Add Data</h2>
        <span className="inline-flex rounded-full border border-line-strong bg-surface-raised px-2.5 py-0.5 text-xs font-medium text-ink-muted">
          Coming soon
        </span>
      </div>
      <p className="text-sm text-ink-muted">
        Upload, validate, and register new prime editing datasets into PE-DB.
      </p>
      <Card>
        <div className="flex items-start gap-4">
          <div className="rounded-lg bg-surface-raised p-2.5 text-primary-600 shrink-0">
            <FileUp className="w-5 h-5" />
          </div>
          <div className="space-y-1.5 text-sm text-ink-muted">
            <p className="font-medium text-ink">
              Dataset ingestion and verification workflow (planned)
            </p>
            <p>
              This section will let you upload custom or standardized datasets,
              validate schema and sequence fields against small verification
              datasets, and ingest them directly into the PE-DB catalog.
            </p>
          </div>
        </div>
      </Card>
    </section>
  )
}

function AddModelPanel() {
  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-2xl font-bold text-ink">Add New Model</h2>
        <p className="text-sm text-ink-muted mt-1">
          Upload a plugin zip, run validation, and activate it for Train and Benchmark.
        </p>
      </div>
      <ServiceGate serviceId="pe-db">
        <ServiceGate serviceId="pe-ensemble">
          <AddModelPage hideHeader />
        </ServiceGate>
      </ServiceGate>
    </section>
  )
}
