import { useState } from 'react'
import HubNavbar, {
  type DatabasePage,
  type EnsemblePage,
  type HomePageId,
  type HubSection,
} from '@components/HubNavbar'
import ServiceGate from '@components/ServiceGate'
import HomePage from '@/pages/HomePage'
import CatalogPage from '@apps/database/pages/CatalogPage'
import ExportPage from '@apps/database/pages/ExportPage'
import BenchmarkPage from '@apps/ensemble/pages/BenchmarkPage'
import ExperimentsPage from '@apps/ensemble/pages/ExperimentsPage'
import DesignPage from '@apps/ensemble/pages/DesignPage'
import TrainingPage from '@apps/ensemble/pages/TrainingPage'
import EnsembleToolPage from '@apps/ensemble/pages/EnsemblePage'
import DocumentationPage from '@apps/ensemble/pages/DocumentationPage'
import WeightsPage from '@apps/ensemble/pages/WeightsPage'
import PipelinePage from '@apps/ensemble/pages/PipelinePage'

function App() {
  const [section, setSection] = useState<HubSection>('home')
  const [homePage, setHomePage] = useState<HomePageId>('overview')
  const [databasePage, setDatabasePage] = useState<DatabasePage>('catalog')
  const [ensemblePage, setEnsemblePage] = useState<EnsemblePage>('experiments')

  const renderContent = () => {
    if (section === 'home') {
      if (homePage === 'docs') return <DocumentationPage />
      return <HomePage page={homePage} />
    }

    if (section === 'database') {
      return (
        <ServiceGate serviceId="pe-db">
          {databasePage === 'catalog' && <CatalogPage />}
          {databasePage === 'export' && <ExportPage />}
        </ServiceGate>
      )
    }

    if (section === 'ensemble') {
      return (
        <ServiceGate serviceId="pe-ensemble">
          {ensemblePage === 'experiments' && <ExperimentsPage />}
          {ensemblePage === 'benchmark' && <BenchmarkPage />}
          {ensemblePage === 'design' && <DesignPage />}
          {ensemblePage === 'train' && <TrainingPage />}
          {ensemblePage === 'pipeline' && <PipelinePage />}
          {ensemblePage === 'ensemble' && <EnsembleToolPage />}
          {ensemblePage === 'weights' && <WeightsPage />}
        </ServiceGate>
      )
    }

    return <HomePage page="overview" />
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-canvas via-canvas to-surface">
      <HubNavbar
        section={section}
        onSectionChange={setSection}
        onHomeLanding={() => {
          setSection('home')
          setHomePage('overview')
        }}
        homePage={homePage}
        onHomePageChange={(page) => {
          setSection('home')
          setHomePage(page)
        }}
        databasePage={databasePage}
        onDatabasePageChange={setDatabasePage}
        ensemblePage={ensemblePage}
        onEnsemblePageChange={setEnsemblePage}
      />
      <main className="container mx-auto px-4 py-8">{renderContent()}</main>
    </div>
  )
}

export default App
