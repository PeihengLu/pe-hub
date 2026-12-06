"""Run Optuna hyperparameter studies (shared by CLI, API, and scheduler)."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from pe_common.splits import (
    SPLIT_COLUMN,
    apply_seed_study_suffix,
    apply_split_study_suffix,
    split_assignment_fingerprint,
)

from ..compute.job_cancel import JobCancelledError, is_cancel_requested
from .config import local_presets_root, tuning_studies_root
from .dataset_key import dataset_preset_key
from .hyperparameter_presets import preset_path_for_model, write_dataset_preset
from .runner import TrainingError, execute_training
from .search_spaces import (
    SearchSpaceSpec,
    materialize_hyperparameters,
    resolve_search_space,
    resolve_study_name,
    search_space_fingerprint_for_spec,
    suggest_trial_hyperparameters,
)
from .tune_jobs import (
    append_log,
    job_log_context,
    mark_failed,
    mark_running,
    mark_succeeded,
)
from .tune_runner import run_tuning_trial
from .tuning_schemas import TuningRequest

logger = logging.getLogger(__name__)

_SEED_IN_NAME = re.compile(r"(?:^|__)seed_(\d+)(?:__|$)")


def _default_study_name(request: TuningRequest) -> str:
    training = request.training
    key = dataset_preset_key(
        study=training.study,
        dataset=training.dataset,
        cell_line=training.cell_line,
        pe_system=training.pe_system,
    )
    slug = (key or training.dataset_name).replace("/", "__")
    return f"{training.model_name.strip().lower()}__{slug}"


def _default_study_storage(study_name: str, root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / f"{study_name}.db"
    return f"sqlite:///{db_path}"


def _seed_from_tuning_request(request: TuningRequest) -> Optional[int]:
    hp = request.training.hyperparameters or {}
    for key in ("seed", "random_state"):
        value = hp.get(key)
        if value is None or str(value).strip() == "":
            continue
        return int(value)
    blob = f"{request.study_name or ''}__{request.training.dataset_name or ''}"
    match = _SEED_IN_NAME.search(blob)
    if match:
        return int(match.group(1))
    return None


def _split_fingerprint_from_training(
    training: Any, *, seed: Optional[int]
) -> Optional[str]:
    records = getattr(training, "records", None)
    if not records:
        return None
    frame = pd.DataFrame(list(records))
    if SPLIT_COLUMN not in frame.columns:
        return None
    return split_assignment_fingerprint(frame, seed=seed)


def _bind_study_identity(
    base_name: str,
    *,
    model_name: str,
    seed: Optional[int],
    split_fingerprint: Optional[str],
    space: Optional[SearchSpaceSpec] = None,
) -> str:
    name = base_name
    if seed is not None:
        name = apply_seed_study_suffix(name, seed)
    if split_fingerprint:
        name = apply_split_study_suffix(name, split_fingerprint)
    return resolve_study_name(name, model_name, space=space)


def _log(message: str, *, job_id: Optional[str]) -> None:
    logger.info(message)
    if job_id:
        append_log(job_id, message)


def _fail_orphan_running_trials(study: Any, *, job_id: Optional[str]) -> int:
    """Mark walltime/kill orphans as FAIL so they do not block resume forever.

    Slurm SIGKILL leaves the in-flight trial in ``RUNNING``. Those slots still
    count toward the attempt budget after this cleanup.
    """
    from optuna.trial import TrialState

    fixed = 0
    for trial in study.get_trials(deepcopy=False):
        if trial.state != TrialState.RUNNING:
            continue
        study.tell(trial.number, state=TrialState.FAIL)
        fixed += 1
        _log(
            f"Marked orphan RUNNING trial {trial.number} as FAIL (resume after kill)",
            job_id=job_id,
        )
    return fixed


def _trial_state_counts(study: Any) -> Dict[str, int]:
    from optuna.trial import TrialState

    counts = {"complete": 0, "fail": 0, "running": 0, "pruned": 0, "waiting": 0, "other": 0}
    for trial in study.get_trials(deepcopy=False):
        if trial.state == TrialState.COMPLETE:
            counts["complete"] += 1
        elif trial.state == TrialState.FAIL:
            counts["fail"] += 1
        elif trial.state == TrialState.RUNNING:
            counts["running"] += 1
        elif trial.state == TrialState.PRUNED:
            counts["pruned"] += 1
        elif trial.state == TrialState.WAITING:
            counts["waiting"] += 1
        else:
            counts["other"] += 1
    return counts


def execute_tuning(
    request: TuningRequest,
    *,
    job_id: Optional[str] = None,
    device_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run an Optuna study and optionally register best weights."""
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover
        raise TrainingError(
            "Optuna is required for tuning. Install with: pip install pe-ensemble"
        ) from exc

    training = request.training
    effective_device = device_id or training.device

    def _run() -> Dict[str, Any]:
        if job_id:
            mark_running(job_id)

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        optimizer_name = (training.hyperparameters or {}).get("optimizer")
        space = resolve_search_space(
            training.model_name,
            optimizer_name=str(optimizer_name) if optimizer_name else None,
            param_overrides=request.search_space_overrides,
        )
        seed = _seed_from_tuning_request(request)
        split_fp = _split_fingerprint_from_training(training, seed=seed)
        base_study_name = request.study_name or _default_study_name(request)
        study_name = _bind_study_identity(
            base_study_name,
            model_name=training.model_name,
            seed=seed,
            split_fingerprint=split_fp,
            space=space,
        )
        storage = request.study_storage or _default_study_storage(
            study_name,
            tuning_studies_root(),
        )
        expected_fingerprint = search_space_fingerprint_for_spec(space)

        _log(
            f"Starting Optuna study {study_name!r} ({request.n_trials} trials, "
            f"search_space={expected_fingerprint}"
            f"{f', seed={seed}' if seed is not None else ''}"
            f"{f', split={split_fp}' if split_fp else ''})",
            job_id=job_id,
        )

        study = optuna.create_study(
            study_name=study_name,
            direction=space.direction,
            storage=storage,
            load_if_exists=True,
        )
        stored_fingerprint = study.user_attrs.get("search_space_fingerprint")
        if stored_fingerprint and stored_fingerprint != expected_fingerprint:
            raise TrainingError(
                f"Study {study_name!r} was created with search space "
                f"{stored_fingerprint!r} but the current code uses {expected_fingerprint!r}. "
                "Choose a new --study-name or remove the existing study database."
            )
        if not stored_fingerprint:
            study.set_user_attr("search_space_fingerprint", expected_fingerprint)
        if seed is not None and study.user_attrs.get("seed") is None:
            study.set_user_attr("seed", int(seed))
        if split_fp:
            stored_split = study.user_attrs.get("split_fingerprint")
            if stored_split and stored_split != split_fp:
                raise TrainingError(
                    f"Study {study_name!r} was created with split "
                    f"{stored_split!r} but the current assignment is {split_fp!r}."
                )
            if not stored_split:
                study.set_user_attr("split_fingerprint", split_fp)

        running_fixed = _fail_orphan_running_trials(study, job_id=job_id)

        def objective(trial: "optuna.Trial") -> float:
            if job_id and is_cancel_requested("tune", job_id):
                raise JobCancelledError(f"Tuning job {job_id} cancelled")
            suggested = suggest_trial_hyperparameters(
                training.model_name, trial, space=space
            )
            fixed = dict(training.hyperparameters or {})
            trial_params = {**suggested, **fixed}
            result = run_tuning_trial(
                training,
                suggested=trial_params,
                register_weights=False,
            )
            _log(
                f"Trial {trial.number}: {space.metric}={result.metric}",
                job_id=job_id,
            )
            return result.metric

        n_target = int(request.n_trials)
        # Attempt budget: every trial row (COMPLETE/FAIL/PRUNED) counts. Orphan
        # RUNNING slots were converted to FAIL above so they do not stick forever.
        n_existing = len(study.get_trials(deepcopy=False))
        n_remaining = max(0, n_target - n_existing)
        counts = _trial_state_counts(study)
        _log(
            f"Study {study_name!r} has complete={counts['complete']} "
            f"fail={counts['fail']} pruned={counts['pruned']} "
            f"running_fixed={running_fixed} → remaining={n_remaining} "
            f"(target {n_target})",
            job_id=job_id,
        )
        if n_remaining > 0:
            # Do not abort the whole study when a single trial crashes (e.g. a
            # transient BatchNorm/batch-size edge case). Failed trials stay in
            # the DB as FAIL and Optuna continues sampling.
            study.optimize(
                objective,
                n_trials=n_remaining,
                catch=(Exception,),
            )

        from optuna.trial import TrialState

        complete = [
            t
            for t in study.get_trials(deepcopy=False)
            if t.state == TrialState.COMPLETE
        ]
        if not complete:
            raise TrainingError(
                f"Study {study_name!r} finished with no COMPLETE trials "
                f"(target {n_target}, existing attempts {len(study.get_trials(deepcopy=False))}). "
                "Re-run with a higher --n-trials or inspect failed trials in the Optuna DB."
            )
        best = study.best_trial
        # Optuna best.params omits SearchSpaceSpec.fixed and pre-remap aliases
        # (e.g. OPED ffn_dim). Materialize so presets/final train match trials.
        best_params = materialize_hyperparameters(
            training.model_name,
            dict(best.params),
            space=space,
        )
        best_params.update(dict(training.hyperparameters or {}))
        # Checkpoint IDs are run-specific; keep load_pretrained in the preset but
        # do not bake a particular weights id into the dataset overlay.
        preset_hyperparameters = {
            key: value for key, value in best_params.items() if key != "weights"
        }

        dataset_key = (
            request.dataset_preset_key
            or dataset_preset_key(
                study=training.study,
                dataset=training.dataset,
                cell_line=training.cell_line,
                pe_system=training.pe_system,
            )
        )
        if dataset_key is None:
            raise TrainingError(
                "Could not derive a dataset preset key. Provide single --study and --dataset "
                "(and optionally single --cell-line / --pe-system), or pass "
                "--dataset-preset-key for merged PE-DB filters."
            )

        provenance = {
            "source": "optuna",
            "study_name": study_name,
            "study_storage": storage,
            "best_trial": int(best.number),
            "metric": space.metric,
            "metric_value": float(best.value),
            "direction": space.direction,
            "n_trials": int(request.n_trials),
            "searched_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }

        preset_path: Optional[Path] = None
        if not request.no_write_preset:
            preset_path = Path(
                request.write_preset
                or preset_path_for_model(
                    training.model_name, root=local_presets_root()
                )
            )
            write_dataset_preset(
                preset_path,
                model_name=training.model_name,
                dataset_key=dataset_key,
                hyperparameters=preset_hyperparameters,
                provenance=provenance,
            )
            _log(f"Wrote local dataset preset to {preset_path}", job_id=job_id)

        final_payload: Optional[Dict[str, Any]] = None
        if request.register_best_weights:
            final_request = training.model_copy(
                update={
                    "hyperparameters": best_params,
                    "hyperparameter_mode": training.hyperparameter_mode,
                    "notes": (training.notes or "optuna best trial"),
                    "device": effective_device,
                }
            )
            final_payload = execute_training(
                final_request,
                device_id=effective_device,
                register_weights=True,
            )
            _log("Registered weights from best trial", job_id=job_id)

        summary = {
            "study_name": study_name,
            "study_storage": storage,
            "dataset_preset_key": dataset_key,
            "best_trial": int(best.number),
            "best_value": float(best.value),
            "metric": space.metric,
            "direction": space.direction,
            "best_hyperparameters": best_params,
            "preset_path": str(preset_path) if preset_path else None,
            "final_training": final_payload,
        }
        if job_id:
            mark_succeeded(job_id, summary)
        return summary

    if job_id:
        with job_log_context(job_id):
            try:
                return _run()
            except JobCancelledError:
                from .tune_jobs import mark_cancelled

                mark_cancelled(job_id)
                raise
            except Exception as exc:  # noqa: BLE001
                mark_failed(job_id, str(exc))
                raise
    return _run()
