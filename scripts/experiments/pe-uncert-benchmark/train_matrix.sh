#!/usr/bin/env bash
# Train crispAIPE (pe_uncert) from scratch with the scratch-benchmark protocol.
#
# holdout_3 × N_SEEDS (default 3) and N_TRIALS (default 10) Optuna trials per
# seed, then register the best weights and score the test split. Same PE-DB
# panels as scripts/experiments/scratch-benchmark.
#
# Usage:
#   ./scripts/experiments/pe-uncert-benchmark/train_matrix.sh
#   BENCHMARKS=deepprime-clinvar ./scripts/experiments/pe-uncert-benchmark/train_matrix.sh
#   INDEX=0 BENCHMARK=pridict1-library1 ./scripts/experiments/pe-uncert-benchmark/train_matrix.sh
#
# ARC (one short L40S job per dataset × seed):
#   ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODELS="${MODELS:-pe_uncert}"
export EXP_PREFIX="${EXP_PREFIX:-pe-uncert-benchmark}"
export RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results}"
export STATE_DIR="${STATE_DIR:-${SCRIPT_DIR}/state}"
if [[ -n "${BENCHMARK:-}" && -z "${BENCHMARKS:-}" ]]; then
    export BENCHMARKS="${BENCHMARK}"
fi
exec "${SCRIPT_DIR}/../scratch-benchmark/01_tune_matrix.sh"
