#!/usr/bin/env bash
# Submit pe_uncert scratch training to Oxford ARC.
#
# One 1-GPU job per dataset × seed (15 panels × 3 seeds = 45 by default).
# Each job is 10 Optuna trials plus the final train and test eval, same
# holdout_3 protocol as the DeepPrime / OPED / PRIDICT2 scratch matrix.
#
# Run from the repo root on htc-login:
#   ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh
#   BENCHMARKS="pridict1-library1 deepprime-clinvar" \
#     ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh
#   DRY_RUN=1 ./scripts/experiments/pe-uncert-benchmark/submit_arc.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ARC_SUBMIT="${REPO_ROOT}/scripts/cluster/oxford-arc/submit.sh"
STAGE="${SCRIPT_DIR}/train_matrix.sh"

if [[ ! -f "${REPO_ROOT}/vendor/plugins/pe_uncert/manifest.yaml" ]]; then
    echo "Error: ${REPO_ROOT}/vendor/plugins/pe_uncert is missing." >&2
    echo "The cluster checkout needs that vendor plugin before these jobs can train." >&2
    exit 1
fi
if [[ ! -x "${ARC_SUBMIT}" && ! -f "${ARC_SUBMIT}" ]]; then
    echo "Error: ${ARC_SUBMIT} not found" >&2
    exit 1
fi

export MODELS=pe_uncert
export EXP_PREFIX="${EXP_PREFIX:-pe-uncert-benchmark}"
export RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results}"
export STATE_DIR="${STATE_DIR:-${SCRIPT_DIR}/state}"
# shellcheck source=../scratch-benchmark/_common.sh
source "${REPO_ROOT}/scripts/experiments/scratch-benchmark/_common.sh"

if [[ -n "${BENCHMARK:-}" && -z "${BENCHMARKS:-}" ]]; then
    export BENCHMARKS="${BENCHMARK}"
fi

ensure_run_id
export RUN_ID

echo "Submitting pe_uncert scratch training — one 1-GPU job per seed"
echo "RUN_ID: ${RUN_ID}"
echo "protocol: ${PROTOCOL} × ${N_SEEDS} seeds × ${N_TRIALS} trials"
echo "results: ${RESULTS_DIR}"
echo ""

SUBMITTED=0
while IFS= read -r row; do
    parse_matrix_row "${row}"
    for index in $(seq 0 $((N_SEEDS - 1))); do
        echo "--- pe_uncert @ ${MATRIX_BENCH} seed_index=${index} ---"
        env \
            MODEL=pe_uncert \
            MODELS=pe_uncert \
            BENCHMARK="${MATRIX_BENCH}" \
            BENCHMARKS="${MATRIX_BENCH}" \
            INDEX="${index}" \
            RUN_ID="${RUN_ID}" \
            EXP_PREFIX="${EXP_PREFIX}" \
            RESULTS_DIR="${RESULTS_DIR}" \
            STATE_DIR="${STATE_DIR}" \
            N_SEEDS="${N_SEEDS}" \
            N_TRIALS="${N_TRIALS}" \
            PROTOCOL="${PROTOCOL}" \
            "${ARC_SUBMIT}" "${STAGE}"
        SUBMITTED=$((SUBMITTED + 1))
        echo ""
    done
done < <(selected_matrix_rows)

echo "Submitted ${SUBMITTED} job(s) (RUN_ID=${RUN_ID})."
echo "Per-seed summaries land in ${RESULTS_DIR}/${RUN_ID}/<cell>/."
