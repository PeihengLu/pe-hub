import { ArrowLeft } from 'lucide-react'
import Card from '@components/Card'
import { PORT_COLORS, type PipelinePortKind } from '@apps/ensemble/utils/pipelineGraphTypes'

interface PipelineTutorialPageProps {
  onBack: () => void
}

const PORT_LEGEND: Array<{ port: PipelinePortKind; label: string; meaning: string }> = [
  {
    port: 'model',
    label: 'model',
    meaning: 'Architecture id (DeepPrime, PRIDICT2, OPED, …).',
  },
  {
    port: 'data',
    label: 'data',
    meaning: 'PE-DB filters + split definition from a Data block.',
  },
  {
    port: 'weights',
    label: 'weights',
    meaning: 'A trained or fine-tuned checkpoint (optionally labeled by CV fold).',
  },
  {
    port: 'hparams',
    label: 'hparams',
    meaning: 'Best Optuna hyperparameters from a Tune block (optional into Train).',
  },
  {
    port: 'ensemble',
    label: 'ensemble',
    meaning: 'Fused member set from an Ensemble block.',
  },
]

const BLOCKS: Array<{
  title: string
  summary: string
  inputs: string[]
  outputs: string[]
  tips: string[]
}> = [
  {
    title: 'Model',
    summary:
      'Source of architecture for Train, Fine-tune, Tune, and Evaluate. Pick the model in the inspector.',
    inputs: ['—'],
    outputs: ['model'],
    tips: [
      'One Model block can fan out to several Train / Fine-tune / Evaluate nodes.',
      'Join ensembles may mix architectures; deep ensembles must share one Model.',
    ],
  },
  {
    title: 'Data',
    summary:
      'Defines which PE-DB rows and splits a step uses. Double-click the block (or use Edit dataset) to open the filter / split modal.',
    inputs: ['—'],
    outputs: ['data'],
    tips: [
      'Mode Train data → may wire into Train, Fine-tune, or Tune.',
      'Mode Eval data → may wire only into Evaluate (test / eval partitions).',
      'When split is CV, connected Train / Fine-tune nodes grow fold-labeled weight outs.',
    ],
  },
  {
    title: 'Tune',
    summary:
      'Optional Optuna HPO provider. Same required inputs as Train; its hparams out can feed Train or Fine-tune.',
    inputs: ['model', 'data (train)'],
    outputs: ['hparams', 'weights (if “Register best weights” is on)'],
    tips: [
      'Does not emit per-fold weight ports — CV is used inside the search.',
      'Leaving Tune unwired is fine: Train uses hyperparameters set on the Train block.',
    ],
  },
  {
    title: 'Train',
    summary: 'Fits a model from scratch on the connected train Data.',
    inputs: ['model', 'data (train)', 'hparams (optional)'],
    outputs: [
      'weights — one port for holdout / merged runs',
      'fold 0 … fold K-1 — when the Data split is CV',
    ],
    tips: [
      'Wire each fold explicitly (to Evaluate, Ensemble, or Fine-tune).',
      'Export writes peen train and captures weights_id into shell variables.',
    ],
  },
  {
    title: 'Fine-tune',
    summary:
      'Continues training from a pretrained weights wire (Train, Tune, or another Fine-tune).',
    inputs: ['model', 'data (train)', 'pretrained weights', 'hparams (optional)'],
    outputs: ['Same fold rules as Train'],
    tips: [
      'Architecture must match the Model block; pretrained weights come from an upstream wire.',
      'Use a (possibly different) train Data block for the fine-tune corpus.',
    ],
  },
  {
    title: 'Ensemble',
    summary: 'Merges two or more weight members into one scorer.',
    inputs: ['member 1 … N (weights)'],
    outputs: ['ensemble'],
    tips: [
      'Join — members may be different architectures (DeepPrime + PRIDICT2 + …).',
      'Deep — all members must share one architecture; score is mean with uncertainty from disagreement.',
      'Grow member slots in the inspector, then wire each fold or model into its own port.',
    ],
  },
  {
    title: 'Evaluate',
    summary: 'Scores weights or an ensemble on held-out eval Data.',
    inputs: ['model', 'data (eval)', 'weights or ensemble'],
    outputs: ['— (terminal for export)'],
    tips: [
      'Only Eval-mode Data blocks may connect here.',
      'Wire a single fold, a Fine-tune checkpoint, or an Ensemble out.',
    ],
  },
]

const ALLOWED: Array<{ from: string; to: string }> = [
  { from: 'Model → model', to: 'Train / Fine-tune / Tune / Evaluate' },
  { from: 'Data (train) → data', to: 'Train / Fine-tune / Tune' },
  { from: 'Data (eval) → data', to: 'Evaluate' },
  { from: 'Tune → hparams', to: 'Train / Fine-tune (optional)' },
  { from: 'Tune → weights', to: 'Fine-tune / Ensemble / Evaluate' },
  { from: 'Train / Fine-tune → weights (or fold N)', to: 'Fine-tune / Ensemble / Evaluate' },
  { from: 'Ensemble → ensemble', to: 'Evaluate' },
]

export default function PipelineTutorialPage({ onBack }: PipelineTutorialPageProps) {
  return (
    <div className="space-y-6">
      <Card>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <button
              type="button"
              onClick={onBack}
              className="inline-flex items-center gap-1.5 text-sm font-medium text-ink-muted hover:text-ink mb-3"
            >
              <ArrowLeft className="w-4 h-4" />
              Back to pipeline
            </button>
            <h2 className="text-xl font-bold text-ink">Pipeline block tutorial</h2>
            <p className="text-ink-muted mt-2 max-w-3xl">
              The canvas is a typed graph: only matching ports connect. Build an experiment by
              placing blocks from the left palette, wiring them, editing Data in the modal, then
              exporting a <code className="bg-surface-raised px-1 rounded text-xs">peen</code>{' '}
              shell script. This page is only reachable from Pipeline.
            </p>
          </div>
        </div>
      </Card>

      <Card title="Port colors">
        <ul className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {PORT_LEGEND.map((item) => (
            <li
              key={item.port}
              className="flex items-start gap-3 rounded-lg border border-line bg-canvas px-3 py-2"
            >
              <span
                className="mt-1.5 h-3 w-3 shrink-0 rounded-full border-2 border-surface"
                style={{ background: PORT_COLORS[item.port] }}
                aria-hidden
              />
              <div>
                <p className="text-sm font-semibold text-ink font-mono">{item.label}</p>
                <p className="text-sm text-ink-muted">{item.meaning}</p>
              </div>
            </li>
          ))}
        </ul>
      </Card>

      <Card title="Allowed links">
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead>
              <tr className="border-b border-line text-ink-faint">
                <th className="py-2 pr-4 font-medium">From</th>
                <th className="py-2 font-medium">To</th>
              </tr>
            </thead>
            <tbody>
              {ALLOWED.map((row) => (
                <tr key={row.from} className="border-b border-line/70">
                  <td className="py-2 pr-4 font-mono text-ink">{row.from}</td>
                  <td className="py-2 text-ink-muted">{row.to}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-ink-faint">
          Cycles are rejected. Deep ensemble members must resolve to one architecture; join may
          mix models.
        </p>
      </Card>

      {BLOCKS.map((block) => (
        <Card key={block.title} title={block.title}>
          <p className="text-ink-muted">{block.summary}</p>
          <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
            <div>
              <p className="font-semibold text-ink mb-1">Inputs</p>
              <ul className="list-disc pl-5 text-ink-muted space-y-1">
                {block.inputs.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
            <div>
              <p className="font-semibold text-ink mb-1">Outputs</p>
              <ul className="list-disc pl-5 text-ink-muted space-y-1">
                {block.outputs.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
          <div className="mt-4">
            <p className="font-semibold text-ink mb-1 text-sm">Tips</p>
            <ul className="list-disc pl-5 text-sm text-ink-muted space-y-1">
              {block.tips.map((tip) => (
                <li key={tip}>{tip}</li>
              ))}
            </ul>
          </div>
        </Card>
      ))}

      <Card title="Suggested starter graph">
        <ol className="list-decimal pl-5 text-sm text-ink-muted space-y-2">
          <li>Add a Model and set the architecture in the inspector.</li>
          <li>Add a train Data block; double-click and choose filters + split (try holdout first).</li>
          <li>Add Train; wire Model → Train and Data → Train.</li>
          <li>
            Optionally add Tune (same Model + Data), wire Tune hparams → Train, then export.
          </li>
          <li>
            For transfer: add Fine-tune + another Data, wire Train weights → Fine-tune pretrained.
          </li>
          <li>
            For fusion: add Ensemble, wire several weight / fold outs into member ports (join for
            mixed architectures).
          </li>
          <li>
            Add eval Data + Evaluate; wire Model, eval Data, and weights or Ensemble into Evaluate.
          </li>
          <li>Copy or download the shell script and run it where <code>peen</code> is installed.</li>
        </ol>
        <button
          type="button"
          onClick={onBack}
          className="mt-6 inline-flex items-center gap-2 rounded-lg bg-primary-600 px-4 py-2 text-sm font-medium text-header hover:bg-primary-700"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to pipeline
        </button>
      </Card>
    </div>
  )
}
