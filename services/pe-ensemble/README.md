# PE Ensemble Service

A FastAPI-based web service for evaluating, training, and creating ensembles of Prime Editing efficiency prediction models.

## Features

- Access to state-of-the-art PE prediction models (DeepPrime, PRIDICT, PRIDICT2, OPED)
- Conventional ML baselines (for example, XGBoost) alongside vendor models
- Model training and evaluation endpoints
- Ensemble prediction capabilities
- Integration with PE Database service for data retrieval

## Models Supported

- **DeepPrime** - CNN-GRU model for PE efficiency prediction
- **PRIDICT2** - Attention-based bidirectional LSTM model for PE efficiency prediction
- **OPED** - Transformer-based model for PE efficiency prediction
- **OptiPrime** - JAX/Flax model; optional, installed by `scripts/install-optiprime-deps.sh`

Plus conventional baselines (XGBoost and friends) in `pe_ensemble/training/model_baselines.py`.

## Code layout

Five subpackages under `pe_ensemble/`, each owning one stage. Cross-service context is in
[`docs/architecture.md`](../../docs/architecture.md).

| Package | Owns |
|---|---|
| `pe_ensemble/models/` | Model wrappers and the weights registry |
| `pe_ensemble/training/` | Train and tune orchestration, data fetching, search spaces |
| `pe_ensemble/evaluation/` | Benchmark jobs and leakage checks |
| `pe_ensemble/ensemble/` | Post-hoc fusion (`join`) and deep-ensemble uncertainty |
| `pe_ensemble/compute/` | Device scheduling, shared `JobStore`, job lifecycle, logging |
| `pe_ensemble/plugins/` | Third-party model plugin discovery and validation |

`main.py` holds every HTTP route; `cli.py` is `peen`. Both call
`pe_ensemble.library` for jobs, catalog, and runners, so HTTP and CLI cannot
drift.

### `pe_ensemble/models/` — wrappers and weights

Every wrapper implements the same lifecycle: `prepare_data` → `train` →
`predict` → `save_model` / `load_model`. `model_factory.py` maps a model name to
its wrapper and `registry.py` describes the vendor weight sets.

| File | Notes |
|---|---|
| `deepprime_wrapper.py` | `GeneInteractionModel`. Trains on `log1p(efficiency)`; `predict` inverts with `expm1`. From-scratch runs fit their own feature normalization and persist `mean.csv` / `std.csv` / `architecture.json` |
| `pridict2_wrapper.py` | `PERNNDistributionModel` from the vendor `prieml_model`. Each run gets a unique scratch `output_dir` |
| `oped_wrapper.py` | `TransformerEncoderModelOrder3` over k-mer tokens. Requires `embedding_size % nhead == 0` |
| `optiprime_wrapper.py` | JAX/Flax; import is lazy so the service still starts without JAX |
| `hparams.py` | Reads vendor aliases and resolves `load_pretrained` / `weights`; does not unify Lightning vs JAX |
| `weights_registry.py` | Disk-backed registry under `weights/`. Manifests are written atomically and index rebuilds take an `fcntl` lock |
| `*_vendor_provenance.py` | Records which vendor checkpoint a weight set descends from; fold predicates live in `author_folds.py` |
| `migrate_weights.py`, `convert_oped_weights.py` | One-off layout and format migrations |

### `pe_ensemble/training/` — orchestration

| File | Notes |
|---|---|
| `runner.py` | The end-to-end run: fetch data → split → train → collect metrics → register weights → mark the job succeeded |
| `data.py` | Fetches formatted data from PE-DB, in-process on the CLI and over HTTP in the service |
| `schemas.py` | Request models. `SplitQueryParams` validates split strategy and fractions up front, so bad requests get a 422 instead of failing mid-run |
| `config.py` | Paths, defaults, environment flags |
| `model_architecture.py` | Architecture override parsing and validation |
| `hyperparameter_presets.py` | Named hyperparameter bundles per model |
| `search_spaces.py` | Optuna distributions per model |
| `tune_runner.py`, `tune_study.py` | Optuna study creation and trial execution |
| `jobs.py` / `tune_jobs.py` | Thin `JobStore` wrappers; manifests under `jobs/` and `tune_jobs/` |
| `dataset_key.py` | Canonical cache/identity key for a dataset + filter combination |
| `progress_log.py`, `conversion_progress.py` | Streaming progress for `GET /train/logs/{job_id}` |
| `model_baselines.py` | Non-deep-learning baselines |
| `pe_db_access.py` | Chooses the in-process library vs HTTP transport |

### `pe_ensemble/compute/` — shared job machinery

`device_scheduler.py` allocates GPUs and queues work per device;
`job_store.py` is the shared filesystem registry (create/list/logs/status);
`job_lifecycle.py` handles kill-and-delete; `job_logging.py` and
`manifest_io.py` provide append-only logs and atomic JSON writes.

### Common tasks

| Task | Where |
|---|---|
| Add a model | New wrapper in `pe_ensemble/models/`, register in `model_factory.py`, add a search space in `pe_ensemble/training/search_spaces.py` |
| Change what a training run records | `pe_ensemble/training/runner.py` (`_training_metadata_from_request`) |
| Change tunable hyperparameters | `pe_ensemble/training/search_spaces.py` and `hyperparameter_presets.py` |
| Add a request field | `pe_ensemble/training/schemas.py`, then thread it through `runner.py` |
| Debug a stuck job | Read the manifest and log under `jobs/<job_id>/` — see [`jobs/README.md`](jobs/README.md) |

## Training and output invariants

Behaviour that is easy to break and worth knowing:

- **Runs are seeded.** Each wrapper calls `seed_training_run` before building the
  model, so weight init and data-loader shuffling are both covered. An explicit
  `seed` reproduces a run exactly.
- **Lightning's own checkpointing is off.** `fit_lightning_module` keeps the best
  state in memory and the registry persists it, so no stray `checkpoints/`
  directory appears in the working directory.
- **Missing efficiency labels are a hard error.** PE-DB drops unmeasured rows
  during standardization, so this only fires for data that bypassed that
  pipeline; wrappers raise rather than imputing `0.0` and training on
  fabricated zeros.
- **Non-finite validation loss is a hard error**, so a diverged run fails visibly
  instead of registering unusable weights.
- **DeepPrime weight sets are self-describing.** `save_model` refuses to write
  without normalization stats, so a reloaded model cannot silently fall back to
  vendor statistics.
- **Job state is filesystem-backed**, not in-memory: it survives restarts and is
  readable without the API. Layout: [`jobs/README.md`](jobs/README.md).

## API Endpoints

- `GET /health` - Health check endpoint
- `GET /models` - List available models
- `POST /train` - Queue an asynchronous training job
- `GET /train/status/{job_id}` - Training job status
- `GET /train/logs/{job_id}` - Incremental training logs
- `GET /train/jobs` - List recent training jobs
- `POST /tune` - Queue an asynchronous Optuna hyperparameter tuning job
- `GET /tune/status/{job_id}` - Tuning job status
- `GET /tune/logs/{job_id}` - Tuning job logs
- `GET /tune/jobs` - List recent tuning jobs
- `GET /devices` - List compute devices (GPU, MPS, XPU, CPU, …)
- `GET /train/devices` - Per-device training occupancy and queue depth
- `GET /data/filter` - Proxy PE-DB filter/export (same contract as PE Hub export)
- `POST /predict` - Sequence prediction stub
- `POST /design` - Enumerate design-policy pegRNAs and rank them. `mode=ensemble` with `ensemble_kind=deep` attaches a per-design uncertainty (member standard deviation)
- `POST /evaluate` - Queue an asynchronous benchmark job
- `GET /evaluate/status/{job_id}` - Benchmark job status and metrics
- `GET /evaluate/logs/{job_id}` - Benchmark job logs
- `GET /evaluate/jobs` - List recent benchmark jobs
- `POST /ensemble` - Queue an ensemble job. `kind=join` fuses members; `kind=deep` averages one model's weight sets and summarizes uncertainty
- `GET /ensemble/methods` - List supported fusion methods (no retrain)
- `GET /ensemble/status/{job_id}` - Ensemble job status and metrics
- `GET /ensemble/logs/{job_id}` - Ensemble job logs
- `GET /ensemble/jobs` - List recent ensemble jobs

## Running Locally

```bash
cd services/pe-ensemble
pip install -e .
PE_DB_URL=http://localhost:8000 uvicorn pe_ensemble.main:app --reload --port 8001
```

The service will be available at http://localhost:8001 by default.

## Development

```bash
# Install dependencies
pip install -e .

# Run development server
PE_DB_URL=http://localhost:8000 uvicorn pe_ensemble.main:app --reload --port 8001
```

## Data format and conversion

Standardized → model-format conversion is owned by the **PE-DB** service
(`GET /api/filter?format=deepprime&cell_line=...&pe_system=...`). PE Ensemble
exposes the same contract in two places:

- **`GET /data/filter`** — direct proxy to PE-DB (same as PE Hub `exportFiltered`)
- **`POST /evaluate`** — fetches via that filter API, then runs metrics

Both accept multi-value filters (`cell_line=adv&cell_line=hela`, etc.). Model
wrappers expect data already in each model's **native** format and do not
convert standardized data themselves. This keeps `pe-common` free of
model-specific conversion logic.

## Weights registry

Pretrained vendor (and plugin) weights live under `services/pe-ensemble/weights/`
and are **tracked in git**. Locally trained weight sets use the same on-disk
layout but are **gitignored**; they are indexed in `local_registry.json` while
`registry.json` only lists git-tracked sources. Each weight set has a
`manifest.json`; trained runs get structured IDs like
`deepprime__hek293t-pe2max__20260608__a1b2c3`. Override the path with
`WEIGHTS_ROOT` only when mounting an external volume.

List checkpoints with `peen weights` or `GET /weights`. Delete trained sets
with `peen weights --model <name> --delete <id> [<id> ...]` or
`POST /weights/delete`. Vendor and plugin sets are refused; remove those by
pull request.

On older checkouts where weights still sit under `vendor/models`, bootstrap once
with `python -m pe_ensemble.models.migrate_weights`.

## Install (cluster / headless)

```bash
# Activate conda/venv first (not system Python)
pip install -e packages/pe-common
pip install -e services/pe-db
pip install -e "services/pe-ensemble[library]"
```

Or: `./scripts/install-clis.sh` (editable install of both CLIs + tab completion + usage summary; refuses Apple CLT Python). Reload completion with `conda deactivate && conda activate <env>`.
This installs the short CLI aliases **`pedb`** / **`peen`** (also `pe-db` / `pe-ensemble`).
The peen CLI always uses in-process `pe_db.library` (same code path as `pedb`), so training,
tuning, evaluation, and ensembling do not require a local PE-DB HTTP server.
The FastAPI web service always fetches PE-DB data over HTTP via `PE_DB_URL`.

## Training CLI and SLURM

Run training without the PE Ensemble HTTP server or PE Hub (logs and job state land under `jobs/`).

Active model plugins under `PLUGINS_ROOT` (default `<repo>/plugins`) are loaded automatically at CLI startup, same as the HTTP service. See [`../../plugins/README.md`](../../plugins/README.md) for how to prepare and activate a plugin for both the web UI and CLI.

### `peen` subcommands

| Command | Purpose |
|---------|---------|
| `peen train` | Train a model (queued via device scheduler by default) |
| `peen tune` | Optuna hyperparameter search (in-process by default; `--queue` for scheduler) |
| `peen evaluate` | Benchmark a registered weight set |
| `peen ensemble` | Fuse members (`--kind join`) or quantify uncertainty (`--kind deep`) |
| `peen design` | Rank pegRNAs with one weight set, a joined ensemble, or a deep ensemble |
| `peen models` / `weights` / `methods` / `devices` | Registry and device listings. `peen weights --model <name> --delete <id> ...` removes trained checkpoints |
| `peen plugins promote <name>` | Move an active plugin from `plugins/<name>/` to `vendor/plugins/<name>/` |
| `peen jobs` / `logs` | Inspect queued or completed jobs |

PE Hub’s Train / Benchmark / Ensemble pages can **Copy CLI** for the current form
(same request builders as the HTTP API). The **Pipeline** canvas wires Model /
Data / optional Tune / Train / Fine-tune / Ensemble / Evaluate blocks and exports
a `peen` shell script (`weights_id` chaining; CV fold ports; join may mix
architectures).

### Deep ensembles

`--kind join` (the default) fuses any members with `--combine` (mean, rank mean, and the rest). `--kind deep` is a deep ensemble: every member is a different registered weight set of the **same** model, usually separate training runs. The point prediction is their mean. Uncertainty is the sample standard deviation across members.

Train each member with its own seed, then evaluate:

```bash
peen ensemble \
  --kind deep \
  --ensemble-name deepprime-seeds \
  --member deepprime:seed-1 \
  --member deepprime:seed-2 \
  --member deepprime:seed-3 \
  --dataset library2 \
  --cell-line HEK293T \
  --pe-system PE2max
```

The job result adds an `uncertainty` block: `mean_std`, `median_std`, Spearman correlation of absolute error with that standard deviation, and the fraction of rows whose absolute error falls within 1 or 2 standard deviations.

The same members score pegRNA designs. Each returned design includes `uncertainty`:

```bash
peen design \
  --mode ensemble \
  --kind deep \
  --design-policy optiprime \
  --member deepprime:seed-1 \
  --member deepprime:seed-2 \
  --sequence 'ATGC(A/G)AAAA'
```

The web Ensemble and Design pages expose the same choice.

### Cluster / headless (in-process PE-DB)

Install both packages, prepare data once, then train without a PE-DB server:

```bash
pip install -e packages/pe-common
pip install -e services/pe-db
pip install -e "services/pe-ensemble[pe-db]"

pedb init   # seed, export, standardize (or skip if datasets/ already prepared)

peen train \
  --model deepprime \
  --dataset-name library2 \
  --dataset library2 \
  --cell-line HEK293T \
  --pe-system PE2max \
  --device cuda:0
```

HPO helpers: [`scripts/hyperparameter/`](../../scripts/hyperparameter/README.md). Dataset recipes: [`scripts/experiments/`](../../scripts/experiments/README.md). PRIDICT 2.0 transfer + ensemble reproduction: [`scripts/experiments/pridict2-reproduction/`](../../scripts/experiments/pridict2-reproduction/README.md).

### Example with architecture overrides

```bash
peen devices

peen train \
  --model deepprime \
  --dataset-name library2 \
  --dataset library2 \
  --cell-line HEK293T \
  --pe-system PE2max \
  --device cuda:0 \
  --dp-hidden-size 128 \
  --dp-num-layers 1 \
  --hyperparameters-json '{"epochs":5,"load_pretrained":false}' \
  --model-kwargs-json '{"pe_system":"PE2max","cell_type":"HEK293T"}' \
  --weights-root /scratch/$USER/pe-ensemble/weights \
  --jobs-root /scratch/$USER/pe-ensemble/jobs
```

Optional model architecture flags (merged into `hyperparameters`; see also `--hyperparameters-json`):

| Model | Flags |
|-------|--------|
| DeepPrime | `--dp-hidden-size`, `--dp-num-layers` |
| OPED | `--oped-embedding-size`, `--oped-ffn-dim`, `--oped-encoder-layers`, `--oped-nhead`, `--oped-dropout` |
| PRIDICT2 | `--pridict2-embed-dim`, `--pridict2-num-hidden-layers`, `--pridict2-dropout` |

### Training hyperparameters

Pass training and regularization settings via `--hyperparameters-json` (a JSON object). By default
(`--hyperparameter-mode merge`) values are layered on top of model baselines and shipped dataset
presets under `config/training_presets/`; Optuna hits land in `config/training_presets_local/`
(gitignored). Use `--hyperparameter-mode replace` to ignore presets and supply the full dict
yourself. Architecture CLI flags and `--pretrained-weights` are also folded into the resolved
hyperparameter dict.

`scheduler` and `scheduler_kwargs` are never loaded from presets; set them explicitly at train
time when needed.

#### Shared (DeepPrime, OPED, PRIDICT2)

| Key | Default | Description |
|-----|---------|-------------|
| `lr` | model-specific | Learning rate |
| `batch_size` | `128` | Minibatch size |
| `weight_decay` | model-specific | L2 regularization (Adam weight decay) |
| `grad_clip` | `1.0` | Max gradient norm; `<= 0` disables clipping |
| `early_stopping_patience` | `10` | Validation epochs without improvement before stop |
| `early_stopping_min_delta` | `0.0` | Minimum validation-loss improvement to reset patience |
| `scheduler` | model-specific | `none`, `step`, `cosine`, or `exponential` |
| `scheduler_kwargs` | model-specific | Scheduler constructor kwargs (see below) |
| `progress_bar` | `false` | PyTorch Lightning progress bar |
| `log_every_n_steps` | `25` | Lightning logging interval |
| `num_workers` | auto | DataLoader worker processes |
| `reshuffle_each_epoch` | `true` | Reshuffle training data each epoch (DeepPrime, OPED) |
| `freezing` | `false` | Freeze backbone layers; auto-`true` with `--pretrained-weights` |
| `load_pretrained` | `false` | Load a registered checkpoint before training |
| `weights` | — | Weight set ID (set automatically by `--pretrained-weights`) |

`scheduler_kwargs` keys: `step` — `step_size`, `gamma`; `cosine` — `t_max`, `eta_min`;
`exponential` — `gamma`.

#### Model-specific keys

| Model | Epoch key | Dropout | Other architecture / training keys |
|-------|---------|---------|-------------------------------------|
| DeepPrime | `epochs` (default `5`) | — | `hidden_size`, `num_layers` (or `--dp-*` flags) |
| OPED | `epoch_num` (default `100`) | `drop_out` / `dropout` (default `0.1`; or `--oped-dropout`) | `embedding_size`, `hidden_size`, `num_encoder_layers`, `nhead` (or `--oped-*` flags). Default scheduler: `step` with `{"step_size": 10, "gamma": 0.95}` |
| PRIDICT2 | `num_epochs` (default `20`) | `p_dropout` / `dropout` (default `0.1`; or `--pridict2-dropout`) | `embed_dim`, `num_hidden_layers`, `bidirection` (or `--pridict2-*` flags); `loss_func` (`MSEloss`, `KLDloss`, `CEloss`); `y_ref` target columns (default `["averageedited"]`); `trainable_layernames` when fine-tuning (default `["decoder"]`) |

Example with regularization and scheduler overrides:

```bash
peen train \
  --model pridict2 \
  --dataset-name library2 \
  --dataset library2 \
  --pridict2-dropout 0.2 \
  --hyperparameters-json '{"lr":0.0003,"weight_decay":0.001,"grad_clip":0.5,"num_epochs":30,"scheduler":"cosine","scheduler_kwargs":{"t_max":30}}'
```

Example OPED training with a smaller architecture:

```bash
peen train \
  --model oped \
  --dataset-name library2 \
  --dataset library2 \
  --oped-embedding-size 64 \
  --oped-ffn-dim 512 \
  --oped-encoder-layers 2 \
  --oped-nhead 4 \
  --hyperparameters-json '{"epoch_num":20,"lr":0.0003}'
```

Fine-tune from a registered checkpoint with `--pretrained-weights` (sets `load_pretrained=true`,
freezes the backbone, and skips architecture flags). DeepPrime always fine-tunes every ensemble
member in the checkpoint together:

```bash
peen train \
  --model deepprime \
  --dataset-name library2 \
  --dataset library2 \
  --cell-line HEK293T \
  --pe-system PE2max \
  --pretrained-weights DeepPrime_base \
  --hyperparameters-json '{"epochs":5,"lr":0.0001}'
```

`POST /train` accepts `device` (`auto`, `cuda:0`, `mps`, `cpu`, …). Multiple jobs can run
concurrently on different devices; the service maintains a per-device queue so only one job
uses a given device at a time.

See [jobs/README.md](jobs/README.md) for queue-only / worker-step patterns.

List available weight sets via `GET /models/{model_name}/weights` or from Python:

```python
from pe_ensemble.models.model_factory import ModelFactory

# DeepPrime: IDs match the original variant directory names.
dp = ModelFactory.create_model("deepprime", pe_system="PE2max", cell_type="HEK293T")
print(dp.list_available_weights())          # ['DeepPrime_base', 'DP_variant_293T_PE4max_Opti_220728', ...]
metrics = dp.evaluate(test_df, weights="DeepPrime_base")

# PRIDICT2: compact IDs use '__' instead of '/'.
pr = ModelFactory.create_model("pridict2")
print(pr.list_available_weights())          # ['pridict1_1__exp_2023-08-25_20-55-53__run_2', ...]
metrics = pr.evaluate(test_df, weights="pridict1_1__exp_2023-08-25_20-55-53__run_2")

# Omit `weights` to evaluate the currently trained/loaded model.
metrics = dp.evaluate(test_df)
```

When `weights` is provided, `evaluate` loads that set first (overriding any
previously loaded model). When it is omitted and no model has been
trained/loaded, `evaluate` raises a `ValueError` listing how to proceed.

## PyTorch environment

DeepPrime, OPED, and PRIDICT2 were originally built against different PyTorch
versions, but they run together here in **one environment** pinned to
`torch>=2.0,<2.9`. The key enabler is that every model loads its weights as a
`state_dict` rather than a full pickled module, so the weights are independent
of the PyTorch version. PRIDICT2 sets the practical floor (it requires
`torch>=2.0`); DeepPrime and OPED state_dicts load on any modern 2.x.

OPED's legacy full-pickle checkpoints are version-fragile and are **not** loaded
at runtime — the wrapper defaults to `pegRNA_Model_Merged_saved.order3_decoder_weights.pt`
and rejects full pickles. Use `python -m pe_ensemble.models.convert_oped_weights` to
regenerate the state_dict if needed. See `vendor/models/README.md` for details.

Verify the unified environment with:

```bash
pytest tests/test_weights_loading.py
```

## Dependencies

This service depends on:
- PE Database service for data retrieval
- Vendor model repositories under `vendor/models/` (each subdirectory is a separate model codebase)
