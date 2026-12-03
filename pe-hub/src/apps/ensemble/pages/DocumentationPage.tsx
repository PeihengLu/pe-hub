import Card from '@components/Card'
import { BookOpen, ExternalLink } from 'lucide-react'
import { serviceDocsUrl } from '@config/services'

export default function DocumentationPage() {
  const docsUrl = serviceDocsUrl('pe-ensemble')
  return (
    <div className="space-y-6">
      <Card title="PE Ensemble API">
        <div className="prose prose-sm max-w-none text-ink-muted">
          <p>
            FastAPI service for training and evaluating prime editing efficiency
            models. Interactive OpenAPI docs:{' '}
            <a
              href={docsUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-primary-600 hover:text-primary-700"
            >
              {docsUrl}
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </p>

          <h3>Models</h3>
          <ul>
            <li>
              <strong>DeepPrime</strong> — CNN-GRU; select a registered weight set for
              evaluation (normalization stats come from the weights)
            </li>
            <li>
              <strong>PRIDICT2</strong> — attention LSTM with transfer learning
            </li>
            <li>
              <strong>OPED</strong> — transformer on pegRNA features
            </li>
          </ul>

          <h3>Data</h3>
          <p>
            Training and evaluation fetch model-format rows from PE Database via{' '}
            <code>GET /data/filter</code> (same filters as the Database Export
            page). Rows with <code>split=test</code> are used for evaluation.
          </p>

          <h3>Experiments</h3>
          <p>
            The Experiments page designs a model × datasheet matrix: holdout 70/15/15, several
            split seeds, and an Optuna search per seed. Each run lists the cell line, PE system,
            fixed training settings, and searched ranges. Recorded results can be selected and
            plotted as Pearson and Spearman heatmaps.
          </p>

          <h3>Evaluate</h3>
          <pre className="bg-surface-raised p-4 rounded overflow-x-auto text-xs">
            <code>{`POST /evaluate
{
  "model_name": "deepprime",
  "weights": "DeepPrime_base",
  "study": "pridict1",
  "dataset": "library2",
  "cell_line": ["hek293t"],
  "pe_system": ["pe2max"],
  "split": {
    "split_strategy": "holdout_2",
    "train_pct": 0.8,
    "test_pct": 0.2
  }
}`}</code>
          </pre>

          <h3>Ensemble</h3>
          <p>
            <code>POST /ensemble</code> queues a multi-model fusion job (same async
            pattern as evaluate). Combine methods include mean, weighted mean,
            median, trimmed mean, rank mean, percentile mean, geometric mean,
            harmonic mean, min, and max. List options with{' '}
            <code>GET /ensemble/methods</code>.
          </p>
          <pre className="bg-surface-raised p-4 rounded overflow-x-auto text-xs">
            <code>{`POST /ensemble
{
  "ensemble_name": "library2_blend",
  "combine": "rank_mean",
  "members": [
    { "model_name": "deepprime", "weights": "DeepPrime_base" },
    { "model_name": "pridict2", "weights": "pridict1_1__exp_..." }
  ],
  "study": ["pridict1"],
  "dataset": ["library2"],
  "split": { "split_strategy": "holdout_2", "test_pct": 0.2 }
}`}</code>
          </pre>

          <h3>Train</h3>
          <p>
            <code>POST /train</code> queues a job (returns <code>job_id</code>).
            Poll <code>GET /train/status/&#123;job_id&#125;</code> and stream logs
            with <code>GET /train/logs/&#123;job_id&#125;?offset=0</code>. Pass{' '}
            <code>device</code> (<code>auto</code>, <code>cuda:0</code>,{' '}
            <code>mps</code>, <code>cpu</code>) to target a specific accelerator.
          </p>

          <h3>CLI export</h3>
          <p>
            Train, Benchmark, and Ensemble pages can copy equivalent{' '}
            <code>peen</code> commands for the current form. The Pipeline page is
            a graphical canvas: Model, Data, Tune (optional hparams into Train),
            Train / Fine-tune (fold-labeled weight outs under CV), Ensemble, and
            Evaluate. Wires are typed; export builds a <code>peen</code> shell
            script that chains <code>weights_id</code> values. Join ensembles may
            mix architectures; deep ensembles require one architecture.
          </p>

          <h3>Weights and devices</h3>
          <ul>
            <li>
              <code>GET /weights</code> — list registered checkpoints.
              <code>DELETE /models/&#123;name&#125;/weights/&#123;id&#125;</code> removes one
              trained set. <code>POST /weights/delete</code> removes several at once
              from a list of model and id pairs. Vendor and plugin weights are
              shipped with the repository and cannot be deleted here.
            </li>
            <li>
              <code>GET /devices</code> — available compute devices
            </li>
            <li>
              <code>GET /train/devices</code> — per-device queue depth
            </li>
          </ul>

          <p className="text-sm text-ink-faint">
            See <code>services/pe-ensemble/README.md</code> and{' '}
            <code>services/pe-ensemble/jobs/README.md</code> in the repository for
            CLI and cluster usage.
          </p>
        </div>
      </Card>

      <Card>
        <div className="flex items-start gap-4">
          <BookOpen className="w-6 h-6 text-primary-600 flex-shrink-0 mt-1" />
          <div>
            <h3 className="font-semibold text-ink">Repository docs</h3>
            <p className="text-ink-muted mt-1 text-sm">
              Root <code>README.md</code> covers the full stack. PE Database
              catalog and export APIs are documented at{' '}
              <code>services/pe-db/README.md</code>.
            </p>
          </div>
        </div>
      </Card>
    </div>
  )
}
