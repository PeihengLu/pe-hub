"""PE Common - Shared utilities for PE Database and PE Ensemble"""

from typing import Any

__version__ = "0.1.0"

from .constants import PROJECT_ROOT, DATA_ROOT, MODEL_ROOT, DEVICE
from .devices import (
    AUTO_DEVICE,
    DeviceDescriptor,
    cuda_index_from_device,
    default_device_id,
    format_devices_for_cli,
    list_device_ids,
    list_devices,
    resolve_device,
    resolve_device_id,
)
from .sequence_utils import (
    align_wt_mut_sequences,
    normalize_target_dna,
    remove_padding,
    shift_coords_after_indel_pad,
    substitution_span_bp,
    unpadded_coordinate,
)
from .data_utils import (
    TARGET_UID_COLUMN,
    add_target_uid,
    allocate_mixed_author_test_loci_to_train,
    build_test_mask_from_group_id,
    compute_target_uid,
    propagate_original_fold_by_target_uid,
    reassign_group_ids_by_target_location,
    target_location_group_series,
    target_uid_series,
)
from .splits import (
    SPLIT_COLUMN,
    SPLIT_SOURCE_COLUMN,
    SplitConfig,
    apply_seed_study_suffix,
    apply_split_study_suffix,
    assign_splits,
    split_assignment_fingerprint,
    split_config_from_params,
    summarize_splits,
    validate_split_config,
)
from .design_rules import (
    KNOWN_DESIGN_RULESETS,
    apply_design_ruleset_mask,
    expand_design_rulesets,
    hsu_c_nudge_homology_length,
)
from .design_candidates import (
    enumerate_design_candidates,
    find_spcas9_pam_sites,
    parse_edit_markup,
)
from .filter_params import (
    FILTER_LIST_FIELDS,
    FILTER_RANGE_FIELDS,
    SPLIT_QUERY_FIELDS,
    CatalogFilterBody,
    CatalogFilterQuery,
    SplitExportQuery,
    coerce_list_param,
    filter_kwargs_from_mapping,
)
from .tunable import (
    TunableParamKind,
    TunableParamSource,
    TunableParamSpec,
    TunableProvider,
    tunable_categorical,
    tunable_float,
    tunable_int,
)

# NOTE: standardized -> model-format conversion lives in the PE-DB service
# (services/pe-db/pe_db/formats/) and is exposed via GET /api/filter.
# PE-Ensemble consumes model-format data from that endpoint; pe-common stays
# free of model-specific conversion logic.

__all__ = [
    # Constants
    "PROJECT_ROOT",
    "DATA_ROOT",
    "MODEL_ROOT",
    "DEVICE",
    "AUTO_DEVICE",
    "DeviceDescriptor",
    "cuda_index_from_device",
    "default_device_id",
    "format_devices_for_cli",
    "list_device_ids",
    "list_devices",
    "resolve_device",
    "resolve_device_id",
    # Sequence utilities
    "align_wt_mut_sequences",
    "normalize_target_dna",
    "remove_padding",
    "shift_coords_after_indel_pad",
    "substitution_span_bp",
    "unpadded_coordinate",
    "build_test_mask_from_group_id",
    "allocate_mixed_author_test_loci_to_train",
    "propagate_original_fold_by_target_uid",
    "reassign_group_ids_by_target_location",
    "target_location_group_series",
    "TARGET_UID_COLUMN",
    "add_target_uid",
    "compute_target_uid",
    "target_uid_series",
    "SplitConfig",
    "apply_seed_study_suffix",
    "apply_split_study_suffix",
    "assign_splits",
    "split_assignment_fingerprint",
    "split_config_from_params",
    "summarize_splits",
    "validate_split_config",
    "SPLIT_COLUMN",
    "SPLIT_SOURCE_COLUMN",
    "list_assigned_folds",
    "has_assigned_cv_folds",
    "select_split_partition",
    "exclude_test_partition",
    "select_evaluation_partition",
    "iter_assigned_cv_folds",
    "resolve_train_val_from_splits",
    "resolve_final_train_val_for_cv_export",
    "FILTER_LIST_FIELDS",
    "FILTER_RANGE_FIELDS",
    "SPLIT_QUERY_FIELDS",
    "KNOWN_DESIGN_RULESETS",
    "apply_design_ruleset_mask",
    "expand_design_rulesets",
    "hsu_c_nudge_homology_length",
    "enumerate_design_candidates",
    "find_spcas9_pam_sites",
    "parse_edit_markup",
    "CatalogFilterBody",
    "CatalogFilterQuery",
    "SplitExportQuery",
    "coerce_list_param",
    "filter_kwargs_from_mapping",
    # Training utilities (lazy-loaded — requires torch)
    "DEFAULT_TRAINING_SEED",
    "EarlyStopping",
    "LightningTrainerConfig",
    "first_hyperparam",
    "resolve_training_seed",
    "seed_training_run",
    "clip_gradients",
    "apply_fine_tune_freezing",
    "build_lr_scheduler",
    "build_group_kfold_indices",
    "ensure_lightning_available",
    "dataloader_kwargs",
    "resolve_dataloader_num_workers",
    "fit_lightning_module",
    "lightning_accelerator_from_device",
    "pearson_spearman",
    "regression_metrics",
    "run_supervised_training_loop",
    # Feature calculations (lazy-loaded)
    "calculate_mfe",
    "calculate_mt_wallace",
    "calculate_gc_content",
]

_TRAINING_EXPORTS = {
    "DEFAULT_TRAINING_SEED",
    "EarlyStopping",
    "LightningTrainerConfig",
    "first_hyperparam",
    "resolve_training_seed",
    "seed_training_run",
    "clip_gradients",
    "apply_fine_tune_freezing",
    "build_lr_scheduler",
    "build_group_kfold_indices",
    "ensure_lightning_available",
    "dataloader_kwargs",
    "resolve_dataloader_num_workers",
    "fit_lightning_module",
    "lightning_accelerator_from_device",
    "pearson_spearman",
    "regression_metrics",
    "run_supervised_training_loop",
}

_FEATURE_EXPORTS = {
    "calculate_mfe",
    "calculate_mt_wallace",
    "calculate_gc_content",
}


def __getattr__(name: str) -> Any:
    if name in _TRAINING_EXPORTS:
        from . import training

        return getattr(training, name)
    if name in _FEATURE_EXPORTS:
        from .features import calculate_mfe, calculate_mt_wallace, calculate_gc_content

        return {
            "calculate_mfe": calculate_mfe,
            "calculate_mt_wallace": calculate_mt_wallace,
            "calculate_gc_content": calculate_gc_content,
        }[name]
    raise AttributeError(f"module 'pe_common' has no attribute '{name}'")
