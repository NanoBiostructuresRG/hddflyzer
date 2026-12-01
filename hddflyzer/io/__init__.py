# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: I001 -- preserve public re-export initialization order

"""Unified persistence layer for HDDFlyzer."""

from .paths import (
    get_dataset_path as get_dataset_path,
    get_features_path as get_features_path,
    get_path as get_path,
)
from .readers import (
    FeatureArtifactValidationError as FeatureArtifactValidationError,
    EXCLUDED_SIMILARITY_FEATURES as EXCLUDED_SIMILARITY_FEATURES,
    FEATURES_FILE as FEATURES_FILE,
    FEATURES_METADATA as FEATURES_METADATA,
    FEATURES_PATTERN as FEATURES_PATTERN,
    NPCLASSIFIER_CSV as NPCLASSIFIER_CSV,
    NPCLASSIFIER_METADATA as NPCLASSIFIER_METADATA,
    PRUNING_METADATA as PRUNING_METADATA,
    REGISTRY_CSV as REGISTRY_CSV,
    SELECTED_FEATURES as SELECTED_FEATURES,
    TANIMOTO_IDS as TANIMOTO_IDS,
    TANIMOTO_MATRIX as TANIMOTO_MATRIX,
    TANIMOTO_METADATA as TANIMOTO_METADATA,
    align_tanimoto_with_npclassifier as align_tanimoto_with_npclassifier,
    load_df as load_df,
    load_features as load_features,
    load_features_table as load_features_table,
    load_npclassifier_success as load_npclassifier_success,
    load_selected_features as load_selected_features,
    load_tanimoto as load_tanimoto,
    validate_features_artifacts as validate_features_artifacts,
    resolve_features_csv as resolve_features_csv,
    resolve_features_csv_latest as resolve_features_csv_latest,
)
from .writers import (
    update_manifest as update_manifest,
    write_json as write_json,
)
