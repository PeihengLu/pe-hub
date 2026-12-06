"""Execute an ensemble evaluation job (shared by API and workers)."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Set

import numpy as np
import pandas as pd
from pe_common.filter_params import filter_kwargs_from_mapping
from pe_common.devices import AUTO_DEVICE, resolve_device, resolve_device_id
from pe_common.training import regression_metrics

from ..compute.job_cancel import JobCancelledError, is_cancel_requested
from ..evaluation.leakage import (
    REASON_TRAIN_TEST_OVERLAP,
    assess_ensemble_leakage,
    collect_ensemble_training_loci,
    ensemble_leak_error_payload,
    exclude_overlapping_loci,
    restrict_to_author_holdout_rows,
)
from ..models.model_factory import ModelFactory
from ..training.config import is_supported_model, model_format_for
from ..training.data import ModelFormatFetchResult, fetch_model_format_result
from ..training.progress_log import model_run_stream_context
from .combine import combine_predictions
from .jobs import append_log, job_log_context, mark_cancelled, mark_failed, mark_running, mark_skipped, mark_succeeded
from .schemas import EnsembleMember, EnsembleRequest
from .uncertainty import member_mean_and_std, uncertainty_summary

logger = logging.getLogger(__name__)


class EnsembleError(Exception):
    """Raised when ensemble input or execution fails."""


def _format_skipped_datasheet(entry: Dict[str, Any]) -> str:
    return (
        f"{entry.get('study')}/{entry.get('dataset')} "
        f"({entry.get('cell_line')}-{entry.get('pe_system')}): "
        f"{entry.get('reason', 'skipped')}"
    )


def _ensemble_skip_reason(fetch: ModelFormatFetchResult) -> Optional[str]:
    if fetch.skipped:
        return "; ".join(_format_skipped_datasheet(entry) for entry in fetch.skipped)
    if fetch.partition_error:
        return fetch.partition_error
    if fetch.total_records > 0:
        return "Converted records exist but the test partition is empty."
    return None


def _extract_label_column(df: pd.DataFrame) -> np.ndarray:
    for column in ("editing_efficiency", "PE_efficiency", "Efficiency", "averageedited"):
        if column in df.columns:
            return df[column].astype(float).to_numpy()
    raise EnsembleError(
        "Could not resolve ground-truth labels from standardized test data. "
        "Expected editing_efficiency, PE_efficiency, Efficiency, or averageedited."
    )


def _resolve_combine_options(request: EnsembleRequest) -> Dict[str, Any]:
    options = dict(request.combine_options)
    if request.combine == "weighted_mean" and "weights" not in options:
        member_weights = [member.member_weight for member in request.members]
        if any(weight is None for weight in member_weights):
            raise EnsembleError("weighted_mean requires member_weight on each member")
        options["weights"] = [float(weight) for weight in member_weights]  # type: ignore[arg-type]
    return options


def _fetch_partition(
    request: EnsembleRequest,
    *,
    model_format: str,
    progress_log: Callable[[str], None],
) -> ModelFormatFetchResult:
    return fetch_model_format_result(
        model_format=model_format,
        split=request.split,
        records=request.records,
        evaluation=True,
        progress_log=progress_log,
        **filter_kwargs_from_mapping(request.model_dump()),
    )


def _align_member_matrix(
    std_df: pd.DataFrame,
    member_frames: List[pd.DataFrame],
    member_predictions: List[List[float]],
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    lengths = [len(std_df)] + [len(frame) for frame in member_frames] + [
        len(preds) for preds in member_predictions
    ]
    alignment = {
        "std_rows": int(len(std_df)),
        "member_rows": [int(len(frame)) for frame in member_frames],
        "prediction_rows": [int(len(preds)) for preds in member_predictions],
        "rows_after_alignment": int(len(std_df)),
    }
    if len(set(lengths)) != 1:
        raise EnsembleError(
            "Ensemble member predictions do not match the test row count: "
            f"std={len(std_df)}, member_rows={alignment['member_rows']}, "
            f"predictions={alignment['prediction_rows']}. "
            "Refusing to truncate labels."
        )
    y_true = _extract_label_column(std_df)
    matrix = np.column_stack(
        [np.asarray(predictions, dtype=float) for predictions in member_predictions]
    )
    return y_true, matrix, alignment


def _predict_member(
    member: EnsembleMember,
    test_df: pd.DataFrame,
    *,
    device,
    progress_log: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> List[float]:
    model_name = member.model_name.strip().lower()
    model = ModelFactory.create_model(model_name, device=device)
    model.load_weights_by_name(member.weights)
    with model_run_stream_context(
        model,
        progress_log,
        cancel_check=cancel_check,
    ):
        predict = getattr(model, "predict_on_frame", None)
        if predict is None:
            from pe_common.model_interface import BasePEModel

            return BasePEModel.predict_on_frame(
                model,
                test_df,
                progress_log=progress_log,
                cancel_check=cancel_check,
            )
        return predict(
            test_df,
            progress_log=progress_log,
            cancel_check=cancel_check,
        )


def _apply_loci_exclusion(
    frame: pd.DataFrame,
    training_loci: Set[str],
) -> pd.DataFrame:
    exclusion = exclude_overlapping_loci(frame, training_loci)
    if exclusion is None:
        return frame
    return exclusion.filtered_df


def execute_ensemble(
    request: EnsembleRequest,
    *,
    job_id: Optional[str] = None,
    device_id: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_device_id = resolve_device_id(device_id or request.device or AUTO_DEVICE)
    device = resolve_device(resolved_device_id)

    for member in request.members:
        model_name = member.model_name.strip().lower()
        if not is_supported_model(model_name):
            raise EnsembleError(f"Invalid model name: {member.model_name}")
        if not member.weights.strip():
            raise EnsembleError(f"weights is required for member {member.model_name}")

    def _log(message: str) -> None:
        logger.info(message)
        if job_id:
            append_log(job_id, message)

    def _raise_if_cancelled() -> None:
        if job_id and is_cancel_requested("ensemble", job_id):
            raise JobCancelledError(f"Ensemble job {job_id} cancelled")

    def _progress_log(message: str) -> None:
        _raise_if_cancelled()
        _log(message)

    context = job_log_context(job_id) if job_id else _null_context()
    with context:
        if job_id:
            mark_running(job_id)
        member_labels = ", ".join(
            f"{member.model_name}:{member.weights}" for member in request.members
        )
        _log(
            f"Starting ensemble={request.ensemble_name} kind={request.kind} "
            f"combine={request.combine} device={resolved_device_id} "
            f"members=[{member_labels}]"
        )

        try:
            _raise_if_cancelled()
            training_loci, loci_detail = collect_ensemble_training_loci(request.members)
            if training_loci is not None:
                _log(
                    f"Ensemble training loci: union of member provenance "
                    f"({loci_detail.get('n_target_loci')} loci, "
                    f"fingerprint={loci_detail.get('loci_fingerprint')})"
                )
            else:
                _log(
                    "Ensemble training loci incomplete: "
                    f"{loci_detail.get('n_members_missing_provenance')} member(s) "
                    "lack recorded provenance"
                )

            std_fetch = _fetch_partition(request, model_format="std", progress_log=_progress_log)
            std_df = std_fetch.df
            if std_df.empty:
                skip_reason = _ensemble_skip_reason(std_fetch)
                if skip_reason:
                    message = f"Skipped ensemble: {skip_reason}"
                    _log(message)
                    payload = {
                        "ensemble_name": request.ensemble_name,
                        "kind": request.kind,
                        "combine": request.combine,
                        "device": resolved_device_id,
                        "skipped": True,
                        "skip_reason": skip_reason,
                        "skipped_datasheets": std_fetch.skipped,
                        "n_samples": 0,
                        "metrics": None,
                        "member_metrics": [],
                        "ensemble_training_loci": loci_detail,
                    }
                    if job_id:
                        mark_skipped(job_id, payload, reason=skip_reason)
                    return payload
                raise EnsembleError("No test data resolved for ensemble evaluation.")

            _log(f"Resolved {len(std_df)} standardized test rows for labels")
            std_df, n_unlabeled_dropped = restrict_to_author_holdout_rows(std_df)
            if n_unlabeled_dropped:
                _log(
                    f"Dropped {n_unlabeled_dropped} unlabeled rows from an "
                    f"author-fold test; evaluating {len(std_df)} remaining rows"
                )

            leak = assess_ensemble_leakage(
                test_df=std_df,
                split=request.split,
                members=request.members,
                eval_datasets=request.dataset,
            )
            leak_exclusion_warning: Optional[Dict[str, Any]] = None
            if leak is not None and leak.is_leak:
                if (
                    leak.reason == REASON_TRAIN_TEST_OVERLAP
                    and not request.allow_data_leak
                ):
                    exclusion = exclude_overlapping_loci(
                        std_df, training_loci or set()
                    )
                    if exclusion is not None and not exclusion.is_empty:
                        std_df = exclusion.filtered_df
                        leak_exclusion_warning = exclusion.warning_payload()
                        _log(leak_exclusion_warning["message"])
                    else:
                        payload = ensemble_leak_error_payload(
                            leak,
                            ensemble_name=request.ensemble_name,
                            device_id=resolved_device_id,
                            n_samples=int(len(std_df)),
                            members=request.members,
                        )
                        payload["kind"] = request.kind
                        if exclusion is not None and exclusion.is_empty:
                            payload["leak"] = {
                                **payload.get("leak", {}),
                                **exclusion.warning_payload(),
                                "message": (
                                    "All evaluation target loci overlap this "
                                    "ensemble's member training data; nothing "
                                    "remains after exclusion."
                                ),
                            }
                        message = (
                            f"Aborting ensemble: potential data leak ({leak.reason}). "
                            f"{payload['leak'].get('message', leak.detail.get('message', ''))}"
                        )
                        _log(message)
                        if job_id:
                            mark_failed(
                                job_id,
                                f"{payload['error_type']}: {leak.reason}",
                                result=payload,
                            )
                        return payload
                elif not request.allow_data_leak:
                    payload = ensemble_leak_error_payload(
                        leak,
                        ensemble_name=request.ensemble_name,
                        device_id=resolved_device_id,
                        n_samples=int(len(std_df)),
                        members=request.members,
                    )
                    payload["kind"] = request.kind
                    message = (
                        f"Aborting ensemble: potential data leak ({leak.reason}). "
                        f"{leak.detail.get('message', '')}"
                    )
                    _log(message)
                    if job_id:
                        mark_failed(
                            job_id,
                            f"{payload['error_type']}: {leak.reason}",
                            result=payload,
                        )
                    return payload

            member_frames: List[pd.DataFrame] = []
            member_predictions: List[List[float]] = []
            member_metrics: List[Dict[str, Any]] = []

            for index, member in enumerate(request.members, start=1):
                _raise_if_cancelled()
                model_name = member.model_name.strip().lower()
                model_format = model_format_for(model_name)
                _progress_log(
                    f"Fetching member {index}/{len(request.members)} "
                    f"({model_name}, format={model_format})"
                )
                member_fetch = _fetch_partition(
                    request,
                    model_format=model_format,
                    progress_log=_progress_log,
                )
                member_df = member_fetch.df
                if member_df.empty:
                    reason = _ensemble_skip_reason(member_fetch) or (
                        f"No test rows for member {model_name}"
                    )
                    raise EnsembleError(reason)
                member_df, _ = restrict_to_author_holdout_rows(member_df)

                if (
                    leak_exclusion_warning is not None
                    and training_loci is not None
                    and not request.allow_data_leak
                ):
                    member_df = _apply_loci_exclusion(member_df, training_loci)
                    if member_df.empty:
                        raise EnsembleError(
                            f"Member {model_name}:{member.weights} has no rows left "
                            "after excluding training-overlapping loci."
                        )

                _progress_log(
                    f"Predicting with member {index}/{len(request.members)} "
                    f"({model_name}, weights={member.weights})"
                )
                predictions = _predict_member(
                    member,
                    member_df,
                    device=device,
                    progress_log=_progress_log,
                    cancel_check=_raise_if_cancelled,
                )
                member_frames.append(member_df)
                member_predictions.append(predictions)

            y_true, prediction_matrix, alignment = _align_member_matrix(
                std_df,
                member_frames,
                member_predictions,
            )
            if prediction_matrix.shape[0] < 2:
                raise EnsembleError("Need at least two aligned test rows for ensemble metrics.")

            combine_options = _resolve_combine_options(request)
            combined = combine_predictions(
                prediction_matrix,
                request.combine,
                options=combine_options,
            )
            uncertainty = None
            if request.kind == "deep":
                _mean, member_std = member_mean_and_std(prediction_matrix)
                uncertainty = uncertainty_summary(y_true, combined, member_std)
            combined_metrics = regression_metrics(y_true, combined.tolist())
            for member_index, member in enumerate(request.members):
                member_metrics.append(
                    {
                        "model_name": member.model_name.strip().lower(),
                        "weights": member.weights,
                        "metrics": regression_metrics(
                            y_true,
                            prediction_matrix[:, member_index].tolist(),
                        ),
                    }
                )

            payload = {
                "ensemble_name": request.ensemble_name,
                "kind": request.kind,
                "combine": request.combine,
                "combine_options": combine_options,
                "device": resolved_device_id,
                "n_samples": int(prediction_matrix.shape[0]),
                "metrics": combined_metrics,
                "member_metrics": member_metrics,
                "alignment": alignment,
                "ensemble_training_loci": loci_detail,
                "members": [
                    {
                        "model_name": member.model_name.strip().lower(),
                        "weights": member.weights,
                    }
                    for member in request.members
                ],
            }
            if uncertainty is not None:
                payload["uncertainty"] = uncertainty
            if leak_exclusion_warning is not None:
                payload["leak_warning"] = leak_exclusion_warning
                _log(
                    "Warning: proceeded after excluding training-overlapping test loci; "
                    "see leak_warning for counts."
                )
            elif leak is not None and leak.is_leak and request.allow_data_leak:
                payload["leak_warning"] = {"reason": leak.reason, **leak.detail}
                _log(
                    f"Warning: proceeded despite potential data leak ({leak.reason}); "
                    "metrics may be optimistic."
                )
            success_line = (
                f"Ensemble succeeded; n_samples={payload['n_samples']} "
                f"pearson={combined_metrics.get('pearson')}"
            )
            if uncertainty is not None and uncertainty.get("mean_std") is not None:
                coverage = uncertainty.get("coverage_1std")
                coverage_text = "n/a" if coverage is None else f"{float(coverage):.3f}"
                success_line += (
                    f" mean_std={float(uncertainty['mean_std']):.4f} "
                    f"coverage_1std={coverage_text}"
                )
            _log(success_line)
            if job_id:
                mark_succeeded(job_id, payload)
            return payload
        except JobCancelledError:
            if job_id:
                mark_cancelled(job_id)
            raise
        except Exception as exc:
            if job_id:
                mark_failed(job_id, str(exc))
            raise


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
