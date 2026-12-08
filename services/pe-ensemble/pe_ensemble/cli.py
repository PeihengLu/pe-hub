#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Command-line interface for PE Ensemble (train, tune, evaluate, ensemble, design)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from pe_common.devices import format_devices_for_cli
from pe_common.filter_params import (
    add_filter_arguments,
    add_split_arguments,
    filter_kwargs_from_namespace,
)

from pe_ensemble import library
from pe_ensemble.library import (
    COMBINE_METHODS,
    DesignRequest,
    EnsembleMember,
    EnsembleRequest,
    EvaluationRequest,
    JobKind,
    PeDbAccessError,
    PeEnsembleLibraryError,
    SplitQueryParams,
    TrainingError,
    TrainingRequest,
    TuningRequest,
    architecture_from_cli_args,
    merge_training_hyperparameters,
    supported_models,
)


def _early_parse(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--plugins-root")
    parser.add_argument("--list-devices", action="store_true")
    return parser.parse_known_args(argv)[0]


def _bootstrap_plugins() -> List[str]:
    return library.load_active_plugins()


def _sync_pe_db_plugins() -> None:
    try:
        library.reload_pe_db_plugins()
    except PeDbAccessError:
        pass


def _parse_json_object(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _add_split_flags(parser: argparse.ArgumentParser) -> None:
    add_split_arguments(
        parser,
        split_strategy_default="holdout_3",
        use_original_fold="boolean_optional",
    )


def _add_filter_flags(parser: argparse.ArgumentParser) -> None:
    add_filter_arguments(parser)


def _add_architecture_flags(parser: argparse.ArgumentParser) -> None:
    arch = parser.add_argument_group("model architecture")
    arch.add_argument("--dp-hidden-size", type=int, default=None)
    arch.add_argument("--dp-num-layers", type=int, default=None)
    arch.add_argument("--oped-embedding-size", type=int, default=None)
    arch.add_argument("--oped-ffn-dim", type=int, default=None)
    arch.add_argument("--oped-encoder-layers", type=int, default=None)
    arch.add_argument("--oped-nhead", type=int, default=None)
    arch.add_argument("--oped-dropout", type=float, default=None)
    arch.add_argument("--pridict2-embed-dim", type=int, default=None)
    arch.add_argument("--pridict2-num-hidden-layers", type=int, default=None)
    arch.add_argument("--pridict2-dropout", type=float, default=None)


def _add_env_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights-root", default=None)
    parser.add_argument("--plugins-root", default=None)
    parser.add_argument("--jobs-root", default=None)
    parser.add_argument(
        "--presets-root",
        default=None,
        help="Writable local HPO overlay (sets TRAINING_PRESETS_ROOT; default training_presets_local/)",
    )
    parser.add_argument("--tuning-jobs-root", default=None)
    parser.add_argument("--device", default="auto")


def _apply_env_overrides(args: argparse.Namespace) -> None:
    if getattr(args, "plugins_root", None):
        os.environ["PLUGINS_ROOT"] = args.plugins_root
    if getattr(args, "weights_root", None):
        os.environ["WEIGHTS_ROOT"] = args.weights_root
    if getattr(args, "jobs_root", None):
        os.environ["TRAINING_JOBS_ROOT"] = args.jobs_root
    if getattr(args, "presets_root", None):
        os.environ["TRAINING_PRESETS_ROOT"] = args.presets_root
    if getattr(args, "tuning_jobs_root", None):
        os.environ["TUNING_JOBS_ROOT"] = args.tuning_jobs_root


def _build_split(args: argparse.Namespace) -> SplitQueryParams:
    strategy = args.split_strategy
    train_pct = args.train_pct
    val_pct = args.val_pct
    test_pct = args.test_pct

    if strategy == "holdout_3":
        train_pct = 0.7 if train_pct is None else train_pct
        val_pct = 0.15 if val_pct is None else val_pct
        test_pct = 0.15 if test_pct is None else test_pct
    elif strategy == "holdout_2":
        train_pct = 0.8 if train_pct is None else train_pct
        val_pct = None
        test_pct = 0.2 if test_pct is None else test_pct
    elif strategy == "cv":
        # Pure k-fold unless the caller passes --test-pct for an outer holdout.
        train_pct = None
        val_pct = None
    elif strategy == "none":
        train_pct = None
        val_pct = None
        test_pct = None

    return SplitQueryParams(
        split_strategy=strategy,
        train_pct=train_pct,
        val_pct=val_pct,
        test_pct=test_pct,
        cv_folds=args.cv_folds,
        use_original_fold=args.use_original_fold,
        original_fold_test_value=args.original_fold_test_value,
        split_random_state=args.split_random_state,
        merge=args.merge,
    )


def build_training_request(args: argparse.Namespace) -> TrainingRequest:
    base = _parse_json_object(getattr(args, "hyperparameters_json", None)) or {}
    if getattr(args, "pretrained_weights", None):
        base["load_pretrained"] = True
        base["weights"] = args.pretrained_weights
    hyperparameters = merge_training_hyperparameters(
        args.model,
        base,
        architecture_from_cli_args(args.model, args),
    )
    return TrainingRequest(
        model_name=args.model,
        dataset_source=getattr(args, "dataset_source", "pe-db"),
        dataset_name=args.dataset_name,
        hyperparameters=hyperparameters or None,
        hyperparameter_mode=getattr(args, "hyperparameter_mode", "merge"),
        split=_build_split(args),
        **filter_kwargs_from_namespace(args),
        model_kwargs=_parse_json_object(getattr(args, "model_kwargs_json", None)),
        notes=getattr(args, "notes", None),
        device=args.device,
    )


def build_tuning_request(args: argparse.Namespace) -> TuningRequest:
    fixed = _parse_json_object(getattr(args, "fixed_hyperparameters_json", None)) or {}
    if getattr(args, "pretrained_weights", None):
        fixed = dict(fixed)
        fixed["load_pretrained"] = True
        fixed["weights"] = args.pretrained_weights
    training = TrainingRequest(
        model_name=args.model,
        dataset_source=getattr(args, "dataset_source", "pe-db"),
        dataset_name=args.dataset_name,
        hyperparameters=fixed or None,
        hyperparameter_mode="replace",
        split=_build_split(args),
        **filter_kwargs_from_namespace(args),
        model_kwargs=_parse_json_object(getattr(args, "model_kwargs_json", None)),
        notes=getattr(args, "notes", None),
        device=args.device,
    )
    return TuningRequest(
        training=training,
        n_trials=args.n_trials,
        study_name=args.study_name,
        study_storage=args.study_storage,
        dataset_preset_key=getattr(args, "dataset_preset_key", None),
        write_preset=args.write_preset,
        no_write_preset=args.no_write_preset,
        register_best_weights=args.register_best_weights,
        search_space_overrides=_parse_json_object(getattr(args, "search_space_json", None)),
    )


def build_evaluation_request(args: argparse.Namespace) -> EvaluationRequest:
    return EvaluationRequest(
        model_name=args.model,
        benchmark_name=args.benchmark_name,
        weights=args.weights,
        split=_build_split(args),
        **filter_kwargs_from_namespace(args),
        device=args.device,
        auto_training_benchmark=not args.custom_benchmark,
        allow_data_leak=args.allow_data_leak,
    )


def parse_ensemble_member(raw: str) -> EnsembleMember:
    parts = raw.split(":")
    if len(parts) < 2:
        raise ValueError(
            f"Invalid --member {raw!r}; expected model:weights or model:weights:member_weight"
        )
    model_name, weights = parts[0], parts[1]
    member_weight = float(parts[2]) if len(parts) > 2 else None
    return EnsembleMember(
        model_name=model_name,
        weights=weights,
        member_weight=member_weight,
    )


def build_ensemble_request(args: argparse.Namespace) -> EnsembleRequest:
    combine_options = _parse_json_object(args.combine_options_json) or {}
    return EnsembleRequest(
        ensemble_name=args.ensemble_name,
        kind=getattr(args, "kind", "join"),
        combine=args.combine,
        combine_options=combine_options,
        members=[parse_ensemble_member(raw) for raw in args.member],
        split=_build_split(args),
        **filter_kwargs_from_namespace(args),
        device=args.device,
        allow_data_leak=bool(getattr(args, "allow_data_leak", False)),
    )


def build_design_request(args: argparse.Namespace) -> DesignRequest:
    members = [parse_ensemble_member(raw) for raw in args.member] or None
    return DesignRequest(
        sequence=args.sequence,
        design_policy=args.design_policy,
        mode=args.mode,
        model_name=args.model,
        weights=args.weights,
        members=members,
        ensemble_kind=args.kind,
        combine=args.combine,
        device=args.device,
        max_edit_distance=args.max_edit_distance,
        top_k=args.top_k,
    )


def _configure_cli_logging() -> None:
    """Send application INFO logs to stdout (SLURM .out) instead of stderr (.err)."""
    root = logging.getLogger()
    if any(
        isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout
        for handler in root.handlers
    ):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)


def _prepare_runtime(argv: Optional[List[str]]) -> Optional[int]:
    """Bootstrap plugins and handle global early-exit flags."""
    _configure_cli_logging()
    library.enable_cli_pe_db_access()
    early = _early_parse(argv)
    if early.list_devices:
        print(format_devices_for_cli())
        return 0
    if early.plugins_root:
        os.environ["PLUGINS_ROOT"] = early.plugins_root
    loaded = _bootstrap_plugins()
    if loaded:
        print(f"Loaded plugins: {', '.join(loaded)}", file=sys.stderr)
    _sync_pe_db_plugins()
    return None


def _add_train_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("train", help="Train a model on PE-DB data")
    parser.add_argument("--model", required=True, choices=list(supported_models()))
    parser.add_argument("--dataset-source", default="pe-db")
    parser.add_argument("--dataset-name", required=True)
    _add_filter_flags(parser)
    _add_split_flags(parser)
    parser.add_argument("--hyperparameters-json", default=None)
    parser.add_argument(
        "--hyperparameter-mode",
        default="merge",
        choices=["merge", "replace"],
    )
    parser.add_argument("--pretrained-weights", default=None)
    parser.add_argument("--model-kwargs-json", default=None)
    _add_architecture_flags(parser)
    parser.add_argument("--notes", default=None)
    _add_env_flags(parser)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--run-existing-job", action="store_true")
    parser.add_argument("--queue-only", action="store_true")
    parser.set_defaults(func=cmd_train)


def _add_tune_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("tune", help="Optuna hyperparameter tuning")
    parser.add_argument("--model", required=True, choices=list(supported_models()))
    parser.add_argument("--dataset-source", default="pe-db")
    parser.add_argument("--dataset-name", required=True)
    _add_filter_flags(parser)
    _add_split_flags(parser)
    parser.add_argument("--fixed-hyperparameters-json", default=None)
    parser.add_argument(
        "--search-space-json",
        default=None,
        help="JSON map of tunable parameter range/choice overrides",
    )
    parser.add_argument(
        "--pretrained-weights",
        default=None,
        help="Fine-tune HPO from this weight ID (sets load_pretrained=True)",
    )
    parser.add_argument("--model-kwargs-json", default=None)
    parser.add_argument("--notes", default=None)
    _add_env_flags(parser)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--study-storage", default=None)
    parser.add_argument(
        "--dataset-preset-key",
        default=None,
        help="Explicit preset lookup key (required for some merged PE-DB filters)",
    )
    parser.add_argument(
        "--write-preset",
        default=None,
        help="Explicit preset YAML path (default: <local-presets-root>/<model>.yaml)",
    )
    parser.add_argument(
        "--no-write-preset",
        action="store_true",
        help="Do not write Optuna best params to the local presets overlay",
    )
    parser.add_argument("--register-best-weights", action="store_true")
    parser.add_argument(
        "--queue",
        action="store_true",
        help="Submit to the device scheduler instead of running in-process",
    )
    parser.add_argument("--job-id", default=None)
    parser.set_defaults(func=cmd_tune)


def _add_evaluate_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("evaluate", help="Benchmark a registered weight set")
    parser.add_argument("--model", required=True, choices=list(supported_models()))
    parser.add_argument("--weights", required=True)
    parser.add_argument("--benchmark-name", default=None)
    _add_filter_flags(parser)
    _add_split_flags(parser)
    parser.set_defaults(
        split_strategy="holdout_2",
        train_pct=0.8,
        val_pct=None,
        test_pct=0.2,
        use_original_fold=True,
    )
    parser.add_argument(
        "--custom-benchmark",
        action="store_true",
        help="Use CLI filters instead of the weight set training metadata",
    )
    parser.add_argument("--allow-data-leak", action="store_true")
    _add_env_flags(parser)
    parser.add_argument("--sync", action="store_true", help="Run in-process without job queue")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--queue-only", action="store_true")
    parser.set_defaults(func=cmd_evaluate)


def _add_ensemble_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser(
        "ensemble",
        help="Fuse member predictions, or score a deep ensemble",
    )
    parser.add_argument("--ensemble-name", required=True)
    parser.add_argument(
        "--kind",
        default="join",
        choices=["join", "deep"],
        help=(
            "join fuses members with --combine. "
            "deep averages distinct weight sets of one model and reports "
            "their standard deviation as uncertainty."
        ),
    )
    parser.add_argument("--combine", default="mean", choices=list(COMBINE_METHODS))
    parser.add_argument("--combine-options-json", default=None)
    parser.add_argument(
        "--member",
        action="append",
        default=[],
        help="Member as model:weights or model:weights:member_weight (repeatable)",
    )
    _add_filter_flags(parser)
    _add_split_flags(parser)
    parser.set_defaults(
        split_strategy="holdout_2",
        train_pct=0.8,
        val_pct=None,
        test_pct=0.2,
        use_original_fold=True,
    )
    _add_env_flags(parser)
    parser.add_argument(
        "--allow-data-leak",
        action="store_true",
        help=(
            "Keep training-overlapping test loci instead of excluding them "
            "(or aborting when provenance is unverifiable)"
        ),
    )
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--queue-only", action="store_true")
    parser.set_defaults(func=cmd_ensemble)


def _add_design_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser(
        "design",
        help="Enumerate pegRNAs and score them with a weight set or ensemble",
    )
    parser.add_argument(
        "--sequence",
        required=True,
        help="Target-strand DNA with one (pre/after) edit annotation",
    )
    parser.add_argument(
        "--design-policy",
        default="optiprime",
        choices=["optiprime", "anzalone"],
    )
    parser.add_argument("--mode", default="single", choices=["single", "ensemble"])
    parser.add_argument("--model", default=None, help="Model name when --mode single")
    parser.add_argument("--weights", default=None, help="Weight set ID when --mode single")
    parser.add_argument(
        "--kind",
        default="join",
        choices=["join", "deep"],
        help="Ensemble scoring mode when --mode ensemble",
    )
    parser.add_argument("--combine", default="mean", choices=list(COMBINE_METHODS))
    parser.add_argument(
        "--member",
        action="append",
        default=[],
        help="Member as model:weights (repeatable; required for --mode ensemble)",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-edit-distance", type=int, default=40)
    _add_env_flags(parser)
    parser.set_defaults(func=cmd_design)


def _add_list_parsers(sub: argparse._SubParsersAction) -> None:
    sub.add_parser("methods", help="List ensemble combine methods").set_defaults(func=cmd_methods)
    models_p = sub.add_parser("models", help="List supported models")
    models_p.set_defaults(func=cmd_models)
    weights_p = sub.add_parser(
        "weights",
        help="List registered weights, or delete trained weight sets",
    )
    weights_p.add_argument(
        "--model",
        default=None,
        help="Limit the list to one model. Required with --delete.",
    )
    weights_p.add_argument(
        "--delete",
        nargs="+",
        default=None,
        metavar="WEIGHT_ID",
        help="Delete one or more trained weight sets for --model. Vendor and plugin weights are refused.",
    )
    weights_p.set_defaults(func=cmd_weights)
    sub.add_parser("devices", help="List compute devices").set_defaults(func=cmd_devices)


def _add_jobs_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("jobs", help="List recent jobs")
    parser.add_argument(
        "--kind",
        default="train",
        choices=["train", "tune", "evaluate", "ensemble"],
    )
    parser.add_argument("--limit", type=int, default=20)
    parser.set_defaults(func=cmd_jobs)


def _add_logs_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("logs", help="Read job logs")
    parser.add_argument("--kind", default="train", choices=["train", "tune", "evaluate", "ensemble"])
    parser.add_argument("job_id")
    parser.add_argument("--offset", type=int, default=0)
    parser.set_defaults(func=cmd_logs)


def _add_plugins_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("plugins", help="Manage model plugins")
    plugins_sub = parser.add_subparsers(dest="plugins_command", required=True)
    promote = plugins_sub.add_parser(
        "promote",
        help="Move an active plugin to vendor/plugins and package a submission zip",
    )
    promote.add_argument("name", help="Plugin directory name")
    promote.set_defaults(func=cmd_plugins_promote)


def cmd_plugins_promote(args: argparse.Namespace) -> int:
    from pe_common.plugins import PluginError

    from pe_ensemble.plugins.manager import promote_plugin_bundle

    try:
        result = promote_plugin_bundle(args.name)
    except FileNotFoundError as exc:
        raise TrainingError(str(exc)) from exc
    except PluginError as exc:
        raise TrainingError(str(exc)) from exc
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name if sys.argv else "peen",
        description="PE Ensemble headless tools (train, tune, evaluate, ensemble, design).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_train_parser(sub)
    _add_tune_parser(sub)
    _add_evaluate_parser(sub)
    _add_ensemble_parser(sub)
    _add_design_parser(sub)
    _add_list_parsers(sub)
    _add_plugins_parser(sub)
    _add_jobs_parser(sub)
    _add_logs_parser(sub)
    return parser


def _print_job_result(kind: str, manifest: Dict[str, Any]) -> None:
    if manifest.get("result") is None and manifest.get("status") not in ("skipped",):
        raise TrainingError(manifest.get("error") or f"{kind} job failed")
    print(json.dumps(manifest.get("result") or manifest, indent=2, default=str))


def _run_queued_job(
    *,
    kind: JobKind,
    request: Any,
    job_id: Optional[str],
    queue_only: bool,
) -> int:
    job_id = library.ensure_job(kind, request, job_id=job_id)
    print(f"job_id={job_id}")
    if queue_only:
        print("Job queued.")
        return 0
    library.submit_job(kind, job_id, request)
    _print_job_result(kind, library.wait_for_job(kind, job_id))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    _apply_env_overrides(args)
    if args.run_existing_job:
        if not args.job_id:
            raise TrainingError("--run-existing-job requires --job-id")
        manifest = library.rerun_training_job(args.job_id)
        if manifest.get("result") is None:
            raise TrainingError(manifest.get("error") or "Training failed")
        print(json.dumps(manifest["result"], indent=2))
        return 0

    request = build_training_request(args)
    job_id = library.ensure_job("train", request, job_id=args.job_id)
    print(f"job_id={job_id}")
    print(f"jobs_root={library.jobs_root()}")
    if args.queue_only:
        print("Job queued.")
        return 0

    library.submit_job("train", job_id, request)
    manifest = library.wait_for_job("train", job_id)
    if manifest.get("result") is None:
        raise TrainingError(manifest.get("error") or "Training failed")
    print(json.dumps(manifest["result"], indent=2))
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    _apply_env_overrides(args)
    request = build_tuning_request(args)

    if args.queue:
        return _run_queued_job(
            kind="tune",
            request=request,
            job_id=args.job_id,
            queue_only=False,
        )

    summary = library.execute_tuning(request, device_id=request.training.device)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    _apply_env_overrides(args)
    request = build_evaluation_request(args)

    if args.sync:
        result = library.execute_evaluation(request, device_id=request.device)
        print(json.dumps(result, indent=2, default=str))
        return 0

    return _run_queued_job(
        kind="evaluate",
        request=request,
        job_id=args.job_id,
        queue_only=args.queue_only,
    )


def cmd_ensemble(args: argparse.Namespace) -> int:
    _apply_env_overrides(args)
    if len(args.member) < 2:
        raise TrainingError("ensemble requires at least two --member entries")
    request = build_ensemble_request(args)

    if args.sync:
        result = library.execute_ensemble(request, device_id=request.device)
        print(json.dumps(result, indent=2, default=str))
        return 0

    return _run_queued_job(
        kind="ensemble",
        request=request,
        job_id=args.job_id,
        queue_only=args.queue_only,
    )


def cmd_design(args: argparse.Namespace) -> int:
    _apply_env_overrides(args)
    if args.mode == "ensemble" and len(args.member) < 2:
        raise TrainingError("design --mode ensemble requires at least two --member entries")
    request = build_design_request(args)
    result = library.execute_design(request)
    print(json.dumps(result, indent=2, default=str))
    return 0


def cmd_methods(args: argparse.Namespace) -> int:
    del args
    for entry in library.combine_method_help():
        print(f"{entry['id']}: {entry['description']}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    del args
    print(json.dumps(library.list_model_catalog(), indent=2))
    return 0


def cmd_weights(args: argparse.Namespace) -> int:
    if args.delete:
        if not args.model:
            raise TrainingError("peen weights --delete requires --model")
        result = library.delete_weights(
            [{"model": args.model, "id": weight_id} for weight_id in args.delete]
        )
        print(json.dumps(result, indent=2))
        return 1 if result["refused"] else 0
    payload = library.list_registered_weights(args.model)
    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    del args
    print(format_devices_for_cli())
    print(json.dumps(library.device_snapshot(), indent=2))
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    print(json.dumps(library.list_jobs(args.kind, limit=args.limit), indent=2, default=str))
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    print(json.dumps(library.job_logs(args.kind, args.job_id, offset=args.offset), indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    # Build the parser and handle shell completion before plugin/DB bootstrap
    # so tab-complete stays fast and does not touch PE-DB.
    parser = build_parser()
    try:
        import argcomplete

        argcomplete.autocomplete(parser)
    except ImportError:
        pass

    early_exit = _prepare_runtime(argv)
    if early_exit is not None:
        return early_exit

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (PeEnsembleLibraryError, TrainingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
