import { Dna, Circle } from 'lucide-react'
import clsx from 'clsx'
import { SERVICES, type ServiceId } from '@config/services'
import { useServiceHealth } from '@context/ServiceHealthProvider'

export type HubSection = 'home' | 'database' | 'ensemble'
export type HomePageId = 'overview' | 'add-data' | 'add-model' | 'docs'
export type DatabasePage = 'catalog' | 'export'
export type EnsemblePage =
  | 'experiments'
  | 'benchmark'
  | 'design'
  | 'train'
  | 'pipeline'
  | 'ensemble'
  | 'weights'

interface HubNavbarProps {
  section: HubSection
  onSectionChange: (section: HubSection) => void
  onHomeLanding: () => void
  homePage: HomePageId
  onHomePageChange: (page: HomePageId) => void
  databasePage: DatabasePage
  onDatabasePageChange: (page: DatabasePage) => void
  ensemblePage: EnsemblePage
  onEnsemblePageChange: (page: EnsemblePage) => void
}

type ServiceHealthVisual = 'up' | 'down' | 'checking'

function resolveServiceHealth(
  health: ReturnType<typeof useServiceHealth>['health'],
  serviceIds: ServiceId[]
): ServiceHealthVisual {
  if (serviceIds.some((id) => health[id].status === 'down')) return 'down'
  if (serviceIds.some((id) => health[id].status === 'checking')) return 'checking'
  return 'up'
}

function StatusDot({ serviceIds }: { serviceIds: ServiceId[] }) {
  const { health } = useServiceHealth()
  const status = resolveServiceHealth(health, serviceIds)

  return (
    <Circle
      className={clsx(
        'w-2 h-2 fill-current',
        status === 'up' && 'text-emerald-400',
        status === 'down' && 'text-red-600',
        status === 'checking' && 'text-amber-300 animate-pulse'
      )}
      aria-hidden
    />
  )
}

export default function HubNavbar({
  section,
  onSectionChange,
  onHomeLanding,
  homePage,
  onHomePageChange,
  databasePage,
  onDatabasePageChange,
  ensemblePage,
  onEnsemblePageChange,
}: HubNavbarProps) {
  const sections: { id: HubSection; label: string; serviceIds?: ServiceId[] }[] = [
    { id: 'home', label: 'Home' },
    { id: 'database', label: 'Database', serviceIds: ['pe-db'] },
    { id: 'ensemble', label: 'Ensemble', serviceIds: ['pe-ensemble'] },
  ]

  const homeNav: { id: HomePageId; label: string }[] = [
    { id: 'overview', label: 'Overview' },
    { id: 'add-data', label: 'Add data' },
    { id: 'add-model', label: 'Add model' },
    { id: 'docs', label: 'Documentation' },
  ]

  const databaseNav: { id: DatabasePage; label: string }[] = [
    { id: 'catalog', label: 'Catalog' },
    { id: 'export', label: 'Export' },
  ]

  // Single-model Evaluate, Train, and Ensemble pages stay in the type union
  // and App routes but are hidden from the nav for now.
  const ensembleNav: { id: EnsemblePage; label: string }[] = [
    { id: 'experiments', label: 'Benchmark' },
    { id: 'pipeline', label: 'Pipeline' },
    { id: 'design', label: 'Design' },
    { id: 'weights', label: 'Weights' },
  ]

  return (
    <nav className="sticky top-0 z-50 bg-header shadow-sm border-b border-header-line">
      <div className="container mx-auto px-4 py-4">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <button
            type="button"
            onClick={onHomeLanding}
            className="flex items-center gap-3 text-left"
          >
            <Dna className="w-8 h-8 text-primary-500" />
            <div>
              <h1 className="text-2xl font-bold text-header-ink">PE Hub</h1>
              <p className="text-xs text-header-faint">
                Prime editing data &amp; models
              </p>
            </div>
          </button>

          <div className="flex flex-wrap items-center gap-2">
            {sections.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onSectionChange(item.id)}
                className={clsx(
                  'inline-flex items-center gap-2 px-4 py-2 rounded-lg font-medium transition-all',
                  section === item.id
                    ? 'bg-primary-600 text-header'
                    : 'text-header-muted hover:bg-header-raised hover:text-header-ink'
                )}
              >
                {item.serviceIds && <StatusDot serviceIds={item.serviceIds} />}
                {item.label}
              </button>
            ))}
          </div>
        </div>

        {section === 'home' && (
          <div className="flex flex-wrap gap-2 mt-4 pt-4 border-t border-header-line">
            {homeNav.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onHomePageChange(item.id)}
                className={clsx(
                  'px-3 py-1.5 rounded-md text-sm font-medium transition-all',
                  homePage === item.id
                    ? 'bg-primary-600 text-header'
                    : 'text-header-muted hover:bg-header-raised hover:text-header-ink'
                )}
              >
                {item.label}
              </button>
            ))}
          </div>
        )}

        {section === 'database' && (
          <div className="flex flex-wrap gap-2 mt-4 pt-4 border-t border-header-line">
            <span className="text-xs font-medium text-header-faint self-center mr-2">
              {SERVICES['pe-db'].shortName}
            </span>
            {databaseNav.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onDatabasePageChange(item.id)}
                className={clsx(
                  'px-3 py-1.5 rounded-md text-sm font-medium transition-all',
                  databasePage === item.id
                    ? 'bg-primary-600 text-header'
                    : 'text-header-muted hover:bg-header-raised hover:text-header-ink'
                )}
              >
                {item.label}
              </button>
            ))}
          </div>
        )}

        {section === 'ensemble' && (
          <div className="flex flex-wrap gap-2 mt-4 pt-4 border-t border-header-line">
            <span className="text-xs font-medium text-header-faint self-center mr-2">
              {SERVICES['pe-ensemble'].shortName}
            </span>
            {ensembleNav.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onEnsemblePageChange(item.id)}
                className={clsx(
                  'px-3 py-1.5 rounded-md text-sm font-medium transition-all',
                  ensemblePage === item.id
                    ? 'bg-primary-600 text-header'
                    : 'text-header-muted hover:bg-header-raised hover:text-header-ink'
                )}
              >
                {item.label}
              </button>
            ))}
          </div>
        )}
      </div>
    </nav>
  )
}
