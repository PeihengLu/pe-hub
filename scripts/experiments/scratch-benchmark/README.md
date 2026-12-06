# Scratch benchmark (from-scratch model comparison)

Cross-model experiment for **DeepPrime**, **OPED**, and **PRIDICT2** on the same
PE-DB panels as `evaluate_base_model_benchmarks.sh`. Each cell uses the
[`datasheet-benchmark`](../datasheet-benchmark/README.md) runner:

- **holdout_3** (70/15/15), **3 random split + init seeds**
- **10 Optuna trials per seed**
- Final train via `register_best_weights`, then test evaluation — **in the same job**

The **OptiPrime model** is excluded (no scratch HPO search space); **lib-mmr** /
**lib-cv** are included as datasets all three models train on.

## Matrix

Multi-condition sheets are **one datasheet per cell** (same split as vendor eval).
Do **not** pool Library-Diverse across HEK / K562 / K562-MLH1dn, or Lib-MMR /
Lib-CV across HEK293T / HeLa × PE2 / PE4.

| Benchmark | Study / dataset(s) | Cell / PE | Split |
|-----------|-------------------|-----------|-------|
| `pridict1-library1` | pridict1 / library1 | HEK293T PE2 | holdout_3 × 3 seeds |
| `pridict2-library-diverse__hek293t` | pridict2 / library-diverse | HEK PE2 | holdout_3 × 3 seeds |
| `pridict2-library-diverse__k562` | pridict2 / library-diverse | K562 PE2 | holdout_3 × 3 seeds |
| `pridict2-library-diverse__k562mlh1dn` | pridict2 / library-diverse | K562-MLH1dn PE2 | holdout_3 × 3 seeds |
| `deepprime-clinvar` | deepprime / deepprime-clinvar | HEK293T PE2 | holdout_3 × 3 seeds |
| `deeppe-pooled` | deeppe / ht + type + position + endo | HEK293T PE2 | holdout_3 × 3 seeds |
| `minsepie-insert-pooled` | minsepie / set12 + 18nt + codon-variant + codon-hek3 | HEK293T PE2 | holdout_3 × 3 seeds |
| `optiprime-lib-mmr__{hek293t,hela}__{pe2,pe4}` | optiprime / lib-mmr | 4 conditions | holdout_3 × 3 seeds |
| `optiprime-lib-cv__{hek293t,hela}__{pe2,pe4}` | optiprime / lib-cv | 4 conditions | holdout_3 × 3 seeds |

All cells use `--protocol holdout_3` (no author folds). Base seed 42 → seeds 42, 43, 44.

Models × benchmarks × seeds = **135 jobs** (15 × 3 × 3). Each job: 10 HPO trials + 1 final train + eval.

crispAIPE uses the same panels in
[`pe-uncert-benchmark`](../pe-uncert-benchmark/README.md) (45 jobs). It is not
part of `MODELS_ALL` here, so a scratch-matrix submit does not retrain it.

### Re-run only the unpooled conditions

If an older run pooled Library-Diverse / Lib-MMR / Lib-CV, re-submit just those
benches (keeps library1 / ClinVar / DeepPE / MinSePIE artifacts if desired under a
new `RUN_ID`):

```bash
BENCHMARKS="pridict2-library-diverse__hek293t pridict2-library-diverse__k562 pridict2-library-diverse__k562mlh1dn \
optiprime-lib-mmr__hek293t__pe2 optiprime-lib-mmr__hek293t__pe4 optiprime-lib-mmr__hela__pe2 optiprime-lib-mmr__hela__pe4 \
optiprime-lib-cv__hek293t__pe2 optiprime-lib-cv__hek293t__pe4 optiprime-lib-cv__hela__pe2 optiprime-lib-cv__hela__pe4" \
  ./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh
```

That is **99** seed jobs (11 × 3 × 3).

## Local usage

```bash
conda activate pe-hub

# Smoke (mini DATA_ROOT, 1 trial, 2 seeds)
SMOKE=1 DEVICE=cuda:0 ./scripts/experiments/scratch-benchmark/run_all.sh

# Full pipeline (sequential; long on ClinVar)
DEVICE=cuda:0 ./scripts/experiments/scratch-benchmark/run_all.sh

# Stages individually
./scripts/experiments/scratch-benchmark/01_tune_matrix.sh   # HPO + train + eval
./scripts/experiments/scratch-benchmark/03_evaluate_matrix.sh  # aggregate (+ leftover eval)
```

### Filter to one model or benchmark

```bash
MODELS=oped BENCHMARKS=deepprime-clinvar \
  ./scripts/experiments/scratch-benchmark/01_tune_matrix.sh

INDEX=0 MODEL=pridict2 BENCHMARK=pridict1-library1 \
  ./scripts/experiments/scratch-benchmark/01_tune_matrix.sh
```

### Resume / skip completed seeds

Optuna studies **resume** remaining trials from the SQLite DB under
`TUNING_STUDIES_ROOT` (default `services/pe-ensemble/tuning_studies/`). Re-run
01 with the same `RUN_ID` / `INDEX` after a walltime kill:

```bash
SKIP_IF_DONE=1 RUN_ID=<id> INDEX=0 MODEL=oped BENCHMARK=deepprime-clinvar \
  ./scripts/experiments/scratch-benchmark/01_tune_matrix.sh
```

`02_train_matrix.sh` is a thin alias for that resume (`SKIP_IF_DONE=1`).

**What gets reused**

| Kill during | On requeue |
|-------------|------------|
| Mid-Optuna trial | Orphan `RUNNING` → `FAIL`; remaining attempt budget continues |
| After HPO, during final train | State `hpo_done` → skip Optuna, only `register_best_weights` + eval |
| After final train, during eval | State `tuned` → eval only |
| Fully done | State `ok` → skip |

Look for a log line like
`complete=C fail=F … → remaining=K (target 10)` — `remaining=0` means HPO is done.

**Do not wipe** `tuning_studies/*.db` between requeues. A search-space change
(`__sp_…` suffix) or a different datasheet/split identity starts a **new** study
(no silent resume).

State files: per-cell under `results/<RUN_ID>/<model>__<bench>/state/` (or under
`/tmp/pe-hub-smoke-*` when `SMOKE=1`).

## ARC submission

From **htc-login** (not on the login node for compute). Defaults in
`env.sh.example`: **short / 12h / L40S**, one GPU.

Each short job is **one seed**: 10 Optuna trials + `register_best_weights` +
eval. That is 11 full holdout_3 trains, not a separate tune stage then train
stage. Smaller sheets (MinSePIE, DeepPE, lib-*, library-diverse, library1)
should fit 12h on L40S. ClinVar (~289k) may hit the wall; re-queue the same
`INDEX` with the same `RUN_ID` and `SKIP_IF_DONE=1` (Optuna continues from
`tuning_studies/*.db`, or skips to final train if state is already `hpo_done`).

```bash
cd $DATA/pe-hub
source scripts/cluster/oxford-arc/env.sh

# Dry-run scheduler validation
DRY_RUN=1 ./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh

# 135 jobs (15 × 3 × 3 seeds), short L40S
./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh

# One model × dataset → 3 seed jobs
MODEL=oped BENCHMARK=deepprime-clinvar \
  ./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh

# One seed only
INDEX=0 MODEL=oped BENCHMARK=deepprime-clinvar \
  ./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh

# Re-queue a timed-out seed (same RUN_ID)
RUN_ID=<id> SKIP_IF_DONE=1 INDEX=2 MODEL=oped BENCHMARK=deepprime-clinvar \
  ./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh

# Aggregate after GPU jobs finish (set RUN_ID from 01 logs / LATEST_RUN_ID)
RUN_ID=<id> ./scripts/cluster/oxford-arc/submit.sh 03_evaluate_matrix.sh

# Legacy: one job per cell (all 3 seeds) — needs medium/48h
SUBMIT_SEEDS=0 ARC_PARTITION=medium ARC_TIME=2-00:00:00 \
  ./scripts/cluster/oxford-arc/submit.sh 01_tune_matrix.sh
```

## Multi-GPU

**Single training/tuning job:** one GPU only. Lightning is configured with `devices=1` in
`pe_common.training`; extra GPUs on the same SLURM allocation stay idle.

**Parallel throughput:** 135 jobs × 1 L40S (`submit.sh 01_tune_matrix.sh`).
Keep `ARC_GPUS=1` and `DEVICE=cuda:0`. Pack seeds with `SUBMIT_SEEDS=0` only if
you want fewer, longer jobs.

Copy run artifacts with rsync on the laptop (see
[`scripts/cluster/oxford-arc/README.md`](../../cluster/oxford-arc/README.md#sync-artifacts-laptop-to-arc)):

```bash
# on laptop — includes scripts/experiments/scratch-benchmark/results/
./scripts/cluster/oxford-arc/pull_from_arc.sh "$USER"
cat scripts/experiments/scratch-benchmark/results/LATEST_RUN_ID
```

## Preferred trained weights (pe-ensemble)

After the matrix finishes, publish the **later correct** runs into a reusable
index (same selection as the Results heatmaps):

| Model | Run |
|-------|-----|
| OPED (all 15 cells) | `20260921T071524Z` |
| DeepPrime / PRIDICT2 unpooled Lib-Diverse + Lib-MMR/CV | `20260917T153347Z` |
| DeepPrime / PRIDICT2 single-condition (Library1, ClinVar, DeepPE, MinSePIE) | `20260911T065340Z` |

```bash
# Label local_registry + write weights_id_map.tsv
python3 scripts/experiments/scratch-benchmark/publish_preferred_weights.py

# Optional: pull blobs from ARC if not already local
ONLY=scratch-weights ./scripts/cluster/oxford-arc/pull_from_arc.sh "$USER"
python3 scripts/experiments/scratch-benchmark/publish_preferred_weights.py
```

### Distributable package (GitHub Release)

Weight blobs are **not** tracked in git. They ship on the shared release tag
`experiment-weights-v1` together with the PRIDICT2 reproduction zip:

```bash
# Stage + zip (~1.8 GB uncompressed payload)
./scripts/experiments/scratch-benchmark/pack_release_weights.sh
# → txt/supplementary/scratch-benchmark-weights.zip  (gitignored)

# Combined release (both experiment zips):
gh release create experiment-weights-v1 \
  txt/supplementary/scratch-benchmark-weights.zip \
  txt/supplementary/pridict2-reproduction-weights.zip \
  --title "Experiment weights (scratch + PRIDICT2 repro)" \
  --notes "See README Installation → Experiment weights."
```

Install on another checkout (also documented in the root [`README.md`](../../../README.md)):

```bash
gh release download experiment-weights-v1 -p scratch-benchmark-weights.zip -D /tmp
./scripts/experiments/scratch-benchmark/install_release_weights.sh \
  /tmp/scratch-benchmark-weights.zip
```

Lookup table (git-tracked, small): [`weights_id_map.tsv`](weights_id_map.tsv).
Labels look like `Scratch holdout3 | OPED | deeppe-pooled | seed_42, r=0.76` in
`peen weights --model oped`.

## Outputs

| Artifact | Location |
|----------|----------|
| Optuna DB | `services/pe-ensemble/tuning_studies/*.db` (`TUNING_STUDIES_ROOT`) |
| Dataset presets | `services/pe-ensemble/config/training_presets_local/` |
| Preferred weight map | `scripts/experiments/scratch-benchmark/weights_id_map.tsv` |
| Release zip (not in git) | `txt/supplementary/scratch-benchmark-weights.zip` |
| Trained weights (runtime) | `services/pe-ensemble/weights/<model>/<weights_id>/` |
| Per-seed checkpoint | `results/<RUN_ID>/<model>__<bench>/state/{repeat_id}.json` (`hpo_done` / `tuned` / `ok`) |
| Per-cell JSONL | `scripts/experiments/scratch-benchmark/results/<RUN_ID>/<model>__<bench>/` |
| Matrix summary | `scripts/experiments/scratch-benchmark/results/<RUN_ID>/summary.csv` |

## Tunable env vars

| Variable | Default | Purpose |
|----------|---------|---------|
| `N_TRIALS` | 10 | Optuna trials **per seed** |
| `N_SEEDS` | 3 | holdout_3 repeats (split + init seeds) |
| `PROTOCOL` | `holdout_3` | datasheet-benchmark protocol |
| `SPLIT_RANDOM_STATE` | 42 | Base seed (seeds are 42, 43, 44) |
| `INDEX` | unset | 0-based seed for cluster fan-out |
| `DEVICE` | auto | CUDA device |

Smoke overrides (`SMOKE=1`): 1 trial, 2 seeds, mini data locally; on ARC use `SMOKE=1` with full data via `submit.sh`.

## Comparison notes

- All models train **from scratch** (`load_pretrained=false`).
- Each seed has its own Optuna study and registered weights; test metrics are mean±std across seeds.
- PRIDICT2 uses `MSEloss` on `averageedited` (same as probe/reproduction).
- ClinVar (~289k rows) is the cell most likely to need a second short job.
- Library-Diverse and Hsu Lib-MMR / Lib-CV match the vendor heatmap’s per-condition columns.
