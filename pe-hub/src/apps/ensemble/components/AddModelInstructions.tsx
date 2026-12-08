import Card from '@components/Card'

export default function AddModelInstructions() {
  return (
    <Card title="How to prepare your plugin">
      <div className="text-sm text-ink-muted space-y-3">
        <p>
          Copy <code className="text-xs bg-surface-raised px-1 rounded">plugins/_template/</code>, fill in{' '}
          <code className="text-xs bg-surface-raised px-1 rounded">manifest.yaml</code>,{' '}
          <code className="text-xs bg-surface-raised px-1 rounded">convert.py</code>, and{' '}
          <code className="text-xs bg-surface-raised px-1 rounded">wrapper.py</code>, zip the folder, then
          upload below. After validation passes, activate to use the model in Train and Benchmark.
        </p>

        <ol className="list-decimal pl-5 space-y-1.5">
          <li>
            <strong className="text-ink">Upload</strong> — zip becomes{' '}
            <span className="text-amber-800">pending</span>
          </li>
          <li>
            <strong className="text-ink">Validate</strong> — harness checks manifest, convert,
            and train/eval smoke tests
          </li>
          <li>
            <strong className="text-ink">Activate</strong> — only when checks pass; model appears
            in Train / Benchmark
          </li>
          <li>
            <strong className="text-ink">Make vendor</strong> — on an active plugin, use the
            button or <code className="text-xs bg-surface-raised px-1 rounded">peen plugins promote &lt;name&gt;</code>.
            That moves the bundle from{' '}
            <code className="text-xs bg-surface-raised px-1 rounded">plugins/</code> to{' '}
            <code className="text-xs bg-surface-raised px-1 rounded">vendor/plugins/</code> and writes a zip.
            Download the zip and attach it on the GitHub submission page. The website accepts the file, so the{' '}
            <code className="text-xs bg-surface-raised px-1 rounded">gh</code> command is not required. In a
            repository checkout you can also commit the directory.
          </li>
        </ol>

        <ul className="list-disc pl-5 space-y-1 text-xs text-ink-faint">
          <li>
            Name: lowercase slug <code className="bg-surface-raised px-1 rounded">[a-z0-9_]+</code>, not a
            built-in (deepprime / oped / pridict2)
          </li>
          <li>
            Zip members sit at the archive root (
            <code className="bg-surface-raised px-1 rounded">manifest.yaml</code>, not a nested folder).
            Ship third-party model code inside the zip, or install it in the service environment first.
          </li>
          <li>
            Wrapper must subclass <code className="bg-surface-raised px-1 rounded">BasePEModel</code>.{' '}
            <code className="bg-surface-raised px-1 rounded">predict()</code> returns one float per row.
            Distributional models collapse to the manifest label column.
          </li>
          <li>
            <code className="bg-surface-raised px-1 rounded">convert()</code> keeps row count and index.
            PE-DB locations are interval endpoints (
            <code className="bg-surface-raised px-1 rounded">protospacer_location_l</code> /{' '}
            <code className="bg-surface-raised px-1 rounded">_r</code>), not masks. Pad or truncate here if
            the model needs a fixed length.
          </li>
          <li>
            <code className="bg-surface-raised px-1 rounded">train()</code> must honor{' '}
            <code className="bg-surface-raised px-1 rounded">epochs</code>. Validation calls it with{' '}
            <code className="bg-surface-raised px-1 rounded">{'{"epochs": 1}'}</code> on a handful of rows
            and a 120s CPU limit. Pretrained weights are optional; the smoke eval loads whatever{' '}
            <code className="bg-surface-raised px-1 rounded">save_to_registry</code> just wrote.
          </li>
        </ul>

        <p className="text-xs text-ink-faint">
          Full guide:{' '}
          <code className="bg-surface-raised px-1 rounded">plugins/README.md</code>
          {' · '}
          Reference:{' '}
          <code className="bg-surface-raised px-1 rounded">testdata/plugins/dummy_model/</code>
          {' · '}
          Worked vendor example:{' '}
          <code className="bg-surface-raised px-1 rounded">vendor/plugins/pe_uncert/</code>
          {' · '}
          LLM prompt:{' '}
          <code className="bg-surface-raised px-1 rounded">docs/plugin-author-llm-prompt.md</code>
        </p>
      </div>
    </Card>
  )
}
