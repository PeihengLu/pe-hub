import { describe, expect, it } from 'vitest'
import { ARC_PROTOCOL } from '@apps/ensemble/experiments/catalog'
import { buildMatrix } from '@apps/ensemble/experiments/matrix'
import {
  buildBenchmarkRsyncCommand,
  buildBenchmarkRunScript,
  parseSyncedBenchmarkFile,
  slugifyBenchmarkName,
} from './benchmarkScript'

describe('benchmarkScript', () => {
  it('slugifies benchmark names safely', () => {
    expect(slugifyBenchmarkName('  My Holdout 3 Run! ')).toBe('my-holdout-3-run')
    expect(slugifyBenchmarkName('')).toBe('custom-benchmark')
  })

  it('builds a local run script that exports env vars and syncs to EXPERIMENTS_ROOT', () => {
    const script = buildBenchmarkRunScript({
      name: 'Local Smoke',
      modelIds: ['deepprime', 'oped'],
      conditionIds: ['deeppe-pooled', 'pridict1-library1'],
      protocol: { ...ARC_PROTOCOL, nSeeds: 2, nTrials: 4 },
      mode: 'local',
      experimentsDir: '/Users/me/pe-hub/experiments',
    })

    expect(script).toContain("export RUN_ID='local-smoke'")
    expect(script).toContain("export MODELS='deepprime oped'")
    expect(script).toContain("export BENCHMARKS='deeppe-pooled pridict1-library1'")
    expect(script).toContain('export N_SEEDS="2"')
    expect(script).toContain('export N_TRIALS="4"')
    expect(script).toContain("export EXPERIMENTS_ROOT='/Users/me/pe-hub/experiments'")
    expect(script).toContain('./scripts/experiments/scratch-benchmark/01_tune_matrix.sh')
    expect(script).toContain('rsync -avz')
  })

  it('writes benchmark results into the experiments folder when scripts live in the app', () => {
    const script = buildBenchmarkRunScript({
      name: 'Local Smoke',
      modelIds: ['deepprime'],
      conditionIds: ['deeppe-pooled'],
      protocol: ARC_PROTOCOL,
      mode: 'local',
      experimentsDir: '/home/me/.local/share/pe-hub/experiments',
      scriptsRoot: '/opt/pe-hub/bundle',
    })
    expect(script).toContain('export RESULTS_DIR="$EXPERIMENTS_ROOT/$RUN_ID"')
    expect(script).toContain(
      "'/opt/pe-hub/bundle/scripts/experiments/scratch-benchmark/01_tune_matrix.sh'"
    )
    expect(script).not.toContain('rsync -avz')
  })

  it('builds a cluster submission script and rsync command', () => {
    const script = buildBenchmarkRunScript({
      name: 'ARC Full',
      modelIds: ['pridict2'],
      conditionIds: ['deepprime-clinvar'],
      protocol: ARC_PROTOCOL,
      mode: 'cluster',
      experimentsDir: '/tmp/my experiments',
      remoteHost: 'alice@htc-login.arc.ox.ac.uk',
      remoteResultsDir: '/data/alice/results/arc-full',
    })
    const rsync = buildBenchmarkRsyncCommand({
      name: 'ARC Full',
      experimentsDir: '/tmp/my experiments',
      remoteHost: 'alice@htc-login.arc.ox.ac.uk',
      remoteResultsDir: '/data/alice/results/arc-full',
    })

    expect(script).toContain('./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh')
    expect(rsync).toBe(
      "mkdir -p '/tmp/my experiments/arc-full' && rsync -avz --progress 'alice@htc-login.arc.ox.ac.uk:/data/alice/results/arc-full/' '/tmp/my experiments/arc-full/'"
    )
  })

  it('parses synced CSV results and builds matrix cells from explicit runs', () => {
    const csv = [
      'model,bench,seed,pearson,spearman,mse,run_id,weights_id',
      'deepprime,deeppe-pooled,42,0.81,0.79,0.02,run1,w1',
      'deepprime,deeppe-pooled,43,0.83,0.81,0.019,run1,w2',
    ].join('\n')

    const spec = parseSyncedBenchmarkFile({
      id: 'synced-1',
      name: 'my-run/summary',
      path: '/tmp/experiments/my-run/summary.csv',
      kind: 'csv',
      content: csv,
    })

    expect(spec).not.toBeNull()
    expect(spec?.source).toBe('synced')
    expect(spec?.modelIds).toEqual(['deepprime'])
    expect(spec?.conditionIds).toEqual(['deeppe-pooled'])

    const cells = buildMatrix(spec!)
    expect(cells).toHaveLength(1)
    expect(cells[0].points).toHaveLength(2)
    expect(cells[0].pearson?.mean).toBeCloseTo(0.82, 5)
  })
})
