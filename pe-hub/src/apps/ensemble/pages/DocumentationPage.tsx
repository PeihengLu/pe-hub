import Card from '@components/Card'
import { ExternalLink } from 'lucide-react'
import { serviceDocsUrl } from '@config/services'

function OpenApiLink({ service }: { service: 'pe-db' | 'pe-ensemble' }) {
  const docsUrl = serviceDocsUrl(service)
  return (
    <a
      href={docsUrl}
      target="_blank"
      rel="noreferrer"
      className="inline-flex items-center gap-1 text-primary-600 hover:text-primary-700"
    >
      {docsUrl}
      <ExternalLink className="w-3.5 h-3.5" />
    </a>
  )
}

function CodeBlock({ children }: { children: string }) {
  return (
    <pre className="bg-surface-raised p-4 rounded overflow-x-auto text-xs text-ink">
      <code>{children}</code>
    </pre>
  )
}

export default function DocumentationPage() {
  return (
    <div className="space-y-6">
      <Card title="Panels">
        <div className="space-y-6 text-sm text-ink-muted">
          <div>
            <h3 className="font-semibold text-ink">Database</h3>
            <ul className="mt-2 space-y-2 list-disc pl-5">
              <li>
                <strong className="text-ink">Catalog</strong> summarizes the registered
                measurements, then lists studies, datasets, and datasheets. A study
                filter narrows the last two tabs.
              </li>
              <li>
                <strong className="text-ink">Export</strong> downloads standardizable
                rows as CSV. Choose a format (<code>std</code>, DeepPrime, OPED,
                PRIDICT, or OptiPrime), optional catalog filters, and an optional
                train/validation/test split. Partial sheets are skipped.
              </li>
            </ul>
          </div>
          <div>
            <h3 className="font-semibold text-ink">Ensemble</h3>
            <ul className="mt-2 space-y-2 list-disc pl-5">
              <li>
                <strong className="text-ink">Benchmark</strong> designs one matrix of
                models, datasheets, and a shared holdout. Export a local or cluster
                script, rsync results into the experiments directory, and read Pearson
                and Spearman heatmaps.
              </li>
              <li>
                <strong className="text-ink">Pipeline</strong> is a canvas of Model,
                Data, Tune, Train, Fine-tune, Ensemble, and Evaluate blocks. Wires are
                typed. Export writes a <code>peen</code> script that chains{' '}
                <code>weights_id</code> values. Join ensembles may mix architectures;
                a deep ensemble uses one architecture.
              </li>
              <li>
                <strong className="text-ink">Design</strong> takes target-strand DNA
                with one <code>(pre/after)</code> edit, applies the OptiPrime or
                Anzalone policy, and ranks SpCas9 pegRNAs by a weight set or an
                ensemble.
              </li>
              <li>
                <strong className="text-ink">Weights</strong> lists registered
                checkpoints. Trained sets can be deleted. Vendor and plugin weights
                stay registered.
              </li>
            </ul>
          </div>
          <p>
            Home holds this guide, the service overview, dataset upload (not yet
            available), and plugin install under Add model.
          </p>
        </div>
      </Card>

      <Card title="PE Database API">
        <div className="space-y-4 text-sm text-ink-muted">
          <p>
            Catalog and export service. Interactive OpenAPI:{' '}
            <OpenApiLink service="pe-db" />
          </p>
          <ul className="space-y-1 list-disc pl-5">
            <li>
              <code>GET /health</code> — service status
            </li>
            <li>
              <code>GET /api/studies</code>, <code>/api/datasets</code>,{' '}
              <code>/api/datasheets</code>, <code>/api/scaffolds</code> — catalog
              tables. Datasets and datasheets accept <code>study</code>.
            </li>
            <li>
              <code>GET /api/statistics</code> — row counts by edit type, delivery,
              target context, and the other catalog fields
            </li>
            <li>
              <code>GET /api/filter</code> — matching datasheets, or converted rows
              when <code>format</code> is set. <code>summary_only=true</code> returns
              counts without rows.
            </li>
            <li>
              <code>POST /api/convert</code> — standardize one exported datasheet
            </li>
            <li>
              <code>POST /api/plugins/reload</code> — reload active format converters
            </li>
          </ul>
          <CodeBlock>
            {`GET /api/filter?format=std&study=pridict1&dataset=library1&target_context=integrated_unmapped`}
          </CodeBlock>
          <p>
            Repeatable filters are <code>study</code>, <code>dataset</code>,{' '}
            <code>cell_line</code>, <code>pe_system</code>, <code>edit_type</code>,{' '}
            <code>edit_length</code>, <code>edit_scope</code>,{' '}
            <code>experimental_method</code>, <code>target_context</code>{' '}
            (<code>native_locus</code>, <code>integrated_unmapped</code>,{' '}
            <code>integrated_mapped</code>), <code>scaffold_name</code>, and{' '}
            <code>design_ruleset</code>. Ranges are <code>edit_efficiency_min</code>{' '}
            and <code>edit_efficiency_max</code>. Split flags include{' '}
            <code>split_strategy</code>, <code>train_pct</code>, <code>val_pct</code>,{' '}
            <code>test_pct</code>, and <code>cv_folds</code>.
          </p>
        </div>
      </Card>

      <Card title="PE Ensemble API">
        <div className="space-y-4 text-sm text-ink-muted">
          <p>
            Training, evaluation, design, and fusion. Interactive OpenAPI:{' '}
            <OpenApiLink service="pe-ensemble" />. Long jobs return a{' '}
            <code>job_id</code>. Poll <code>GET /&lt;kind&gt;/status/&#123;job_id&#125;</code>{' '}
            and read <code>GET /&lt;kind&gt;/logs/&#123;job_id&#125;?offset=0</code>.
            Kinds are <code>train</code>, <code>tune</code>, <code>evaluate</code>,
            and <code>ensemble</code>.
          </p>
          <ul className="space-y-1 list-disc pl-5">
            <li>
              <code>GET /models</code>, <code>GET /weights</code>,{' '}
              <code>GET /devices</code> — registered models, checkpoints, and compute
              devices
            </li>
            <li>
              <code>POST /train</code> and <code>POST /tune</code> — fit or search
              hyperparameters on rows from PE Database
            </li>
            <li>
              <code>POST /evaluate</code> — score one registered weight set on a
              held-out split
            </li>
            <li>
              <code>POST /ensemble</code> — fuse members (<code>kind=join</code>) or
              score several weight sets of one model (<code>kind=deep</code>).{' '}
              <code>GET /ensemble/methods</code> lists join methods.
            </li>
            <li>
              <code>POST /design</code> — enumerate and rank pegRNAs for one annotated
              sequence
            </li>
            <li>
              <code>GET /data/filter</code> — same catalog filters as Database Export,
              proxied into model format
            </li>
            <li>
              <code>POST /models/plugins</code>, then{' '}
              <code>POST /models/plugins/&#123;name&#125;/validate</code> and{' '}
              <code>POST /models/plugins/&#123;name&#125;/activate</code> — the Add
              model flow
            </li>
          </ul>
          <CodeBlock>
            {`POST /evaluate
{
  "model_name": "deepprime",
  "weights": "DeepPrime_base",
  "study": "pridict1",
  "dataset": "library1",
  "split": { "split_strategy": "holdout_2", "train_pct": 0.8, "test_pct": 0.2 }
}`}
          </CodeBlock>
          <p>
            Pass <code>device</code> as <code>auto</code>, <code>cuda:0</code>,{' '}
            <code>mps</code>, or <code>cpu</code>.{' '}
            <code>DELETE /models/&#123;name&#125;/weights/&#123;id&#125;</code> removes
            one trained set. <code>POST /weights/delete</code> removes several.
            Vendor and plugin weights cannot be deleted.
          </p>
        </div>
      </Card>

      <Card title="CLI">
        <div className="space-y-4 text-sm text-ink-muted">
          <p>
            <code>pedb</code> is the database CLI. <code>peen</code> is the ensemble
            CLI. Both accept the same catalog filters as the HTTP APIs (
            <code>--study</code>, <code>--dataset</code>, <code>--cell-line</code>,{' '}
            <code>--target-context</code>, and the rest). Repeat a list flag to pass
            more than one value. Install them with{' '}
            <code>./scripts/install-clis.sh</code> from the repository root.
          </p>
          <div>
            <h3 className="font-semibold text-ink">pedb</h3>
            <CodeBlock>
              {`pedb init
pedb studies
pedb datasets --study pridict1
pedb datasheets --study pridict1 --dataset library1
pedb statistics --target-context native_locus
pedb filter --format deepprime --study pridict1 --dataset library1 --out library1.json
pedb export --study deepprime
pedb standardize --study deepprime
pedb cache-clear
pedb plugins reload`}
            </CodeBlock>
            <p className="mt-2">
              <code>init</code> seeds the catalog, exports raw tables, and
              standardizes them. <code>filter --format</code> writes model-ready
              rows (<code>.json</code>, <code>.csv</code>, or <code>.parquet</code>).
              Add <code>--summary-only</code> for counts, or{' '}
              <code>--split-strategy</code>, <code>--train-pct</code>, and{' '}
              <code>--test-pct</code> to assign splits.
            </p>
          </div>
          <div>
            <h3 className="font-semibold text-ink">peen</h3>
            <CodeBlock>
              {`peen models
peen weights --model deepprime
peen devices
peen train --model deepprime --dataset-name clinvar_hek \\
  --study deepprime --dataset deepprime-clinvar \\
  --split-strategy holdout_2 --train-pct 0.8 --test-pct 0.2
peen tune --model deepprime --dataset-name clinvar_hek --study deepprime
peen evaluate --model deepprime --weights DeepPrime_base \\
  --study pridict1 --dataset library1 --custom-benchmark
peen ensemble --ensemble-name library1_blend --kind join --combine rank_mean \\
  --member deepprime:DeepPrime_base \\
  --member pridict2:pridict1_1__exp_2023-08-25_20-55-53__run_0 \\
  --study pridict1 --dataset library1
peen design --sequence 'ATCG(A/G)TCG' --design-policy optiprime \\
  --mode single --model deepprime --weights DeepPrime_base
peen jobs --kind train
peen logs --kind train JOB_ID
peen plugins promote PLUGIN_NAME`}
            </CodeBlock>
            <p className="mt-2">
              <code>train</code> and <code>tune</code> need <code>--model</code> and{' '}
              <code>--dataset-name</code>. <code>--pretrained-weights</code> starts
              a fine-tune. <code>ensemble --kind deep</code> averages weight sets of
              one model and reports their spread. <code>design --mode ensemble</code>{' '}
              repeats <code>--member model:weights</code>. Benchmark and Pipeline
              can copy an equivalent <code>peen</code> command from the current form.
            </p>
          </div>
        </div>
      </Card>
    </div>
  )
}
