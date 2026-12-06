# pe_uncert scratch training (ARC)

From-scratch training for **crispAIPE** (`pe_uncert`) on the same PE-DB panels as
the [scratch benchmark](../scratch-benchmark/README.md). OptiPrime stays a
dataset only. DeepPrime, OPED, and PRIDICT2 are not resubmitted.

Each job is one seed:

- **holdout_3** (70/15/15), base seed 42 → seeds 42, 43, 44
- **10 Optuna trials** (`lr`, `weight_decay`, `batch_size`, `dropout`)
- up to **100 epochs** with early stopping (patience 12)
- best checkpoint registered, then the test split is scored

That is **45 jobs** (15 datasets × 3 seeds). ClinVar is the one most likely to
hit the 12-hour short partition; re-queue that seed with the same `RUN_ID`.

## Submit on ARC

From the repo root on **htc-login**, after `vendor/plugins/pe_uncert/` is on that
checkout:

```bash
cd $DATA/pe-hub
source scripts/cluster/oxford-arc/env.sh

# Dry-run
DRY_RUN=1 ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh

# All 15 panels × 3 seeds
./scripts/experiments/pe-uncert-benchmark/submit_arc.sh

# Two of the large panels only (library1 and ClinVar) → 6 jobs
BENCHMARKS="pridict1-library1 deepprime-clinvar" \
  ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh
```

Re-queue a timed-out seed (Optuna resumes from `tuning_studies/*.db`):

```bash
RUN_ID=<id> SKIP_IF_DONE=1 INDEX=2 BENCHMARK=deepprime-clinvar \
  ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh
```

`SKIP_IF_DONE` is forwarded by `submit.sh` (`--export=ALL`).

## Local smoke

```bash
conda activate pe-hub
SMOKE=1 DEVICE=cpu BENCHMARKS=pridict1-library1 \
  ./scripts/experiments/pe-uncert-benchmark/train_matrix.sh
```

## Outputs

| Artifact | Location |
|----------|----------|
| Per-seed state and metrics | `scripts/experiments/pe-uncert-benchmark/results/<RUN_ID>/pe_uncert__<bench>/` |
| Optuna studies | `services/pe-ensemble/tuning_studies/*.db` |
| Registered weights | `services/pe-ensemble/weights/pe_uncert/<id>/` |

Weights are gitignored local checkpoints. Pull them with the usual ARC rsync
(`ONLY=scratch-weights` does not include this tree; copy
`services/pe-ensemble/weights/pe_uncert/` and the results directory).
