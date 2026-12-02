# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Correlation statistics for molecular descriptors.

Provides two analysis modes:

base_stats
    Pearson + Spearman correlations for BASE descriptors.

hddf_stats
    Pearson + Spearman correlations for the five HDDF descriptors.

Each mode writes only two files:

    *_correlation_stats.csv
        Canonical long-form pairwise correlation table.

    *_correlation_metadata.json
        Compact metadata, strongest pairs, and mode-specific summary.
"""

import hashlib
import itertools
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from hddflyzer.config import (
    EXCLUDED_CATEGORIES,
    EXCLUDED_DESCRIPTORS,
    get_dataset_path,
    get_path,
    load_descriptor_config,
)
from hddflyzer.io import update_manifest
from hddflyzer.io.readers import _load_features_with_identity
from hddflyzer.utils.descriptors import (
    get_zero_variance_descriptors,
    strength_label,
)
from hddflyzer.utils.naming import sanitize_tag

NONCORR_THRESHOLD = 0.30

HDDF_COLUMNS = [
    "QED",
    "LeadLikeness_Score",
    "Pharma_Complexity",
    "Synthetic_Accessibility",
    "Desirability_Profile",
]
HDDF_NAMES = {
    "QED": "Drug-likeness (QED)",
    "LeadLikeness_Score": "Lead Optimization Potential",
    "Pharma_Complexity": "Pharmacophore Richness",
    "Synthetic_Accessibility": "Synthetic Accessibility",
    "Desirability_Profile": "Desirability Profile",
}

_CORRELATION_ERRORS = (ArithmeticError, RuntimeError, TypeError, ValueError)


class CorrelationValidationError(ValueError):
    """Raised when a correlation result is incomplete or inconsistent."""


class CorrelationPublicationError(RuntimeError):
    """Raised when correlation artifacts cannot be published atomically."""


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _matrix_correlation(
    df: pd.DataFrame,
    columns: list[str],
    method: Literal["pearson", "spearman"],
    constant_columns: set[str],
) -> pd.DataFrame:
    matrix = df[columns].corr(method=method)
    if list(matrix.index) != columns or list(matrix.columns) != columns:
        raise CorrelationValidationError(
            f"{method} matrix has an unexpected descriptor ordering"
        )
    for a in columns:
        for b in columns:
            value = matrix.loc[a, b]
            if a not in constant_columns and b not in constant_columns and not np.isfinite(value):
                raise CorrelationValidationError(
                    f"{method} matrix contains a non-finite eligible value for {a} vs {b}"
                )
    return matrix


def calculate_correlations(
    df: pd.DataFrame,
    columns: list[str],
    names: dict[str, str],
) -> tuple[
    pd.DataFrame | None,
    pd.DataFrame | None,
    pd.DataFrame,
    dict[str, object],
]:
    """
    Calculate pairwise Pearson and Spearman correlations.

    The square Pearson/Spearman matrices are returned for API compatibility,
    but are not persisted by default. The long-form stats_df is the canonical
    output used by downstream modules.
    """
    n = len(df)
    k = len(columns)
    m = k * (k - 1) // 2
    alpha = 0.05
    alpha_bonf = alpha / m if m > 0 else alpha

    rows: list[dict[str, object]] = []
    constant_pairs: list[dict[str, str]] = []
    failed_pairs: list[dict[str, str]] = []
    constant_columns = {
        column for column in columns
        if np.isfinite(df[column].to_numpy(dtype=float)).all()
        and np.std(df[column].to_numpy(dtype=float)) == 0
    }
    for a, b in itertools.combinations(columns, 2):
        x = df[a].to_numpy(dtype=float)
        y = df[b].to_numpy(dtype=float)
        if a in constant_columns or b in constant_columns:
            constant_pairs.append({
                "var_a": a,
                "var_b": b,
                "reason": "constant_input",
            })
            continue
        try:
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise CorrelationValidationError("input contains non-finite values")
            r_p, p_p = pearsonr(x, y)
            r_s, p_s = spearmanr(x, y, nan_policy="omit")
            r_p_value = float(r_p)
            p_p_value = float(p_p)
            r_s_value = float(r_s)
            p_s_value = float(p_s)
            if not all(np.isfinite(value) for value in (
                r_p_value, p_p_value, r_s_value, p_s_value,
            )):
                raise CorrelationValidationError(
                    "provider returned a non-finite coefficient or p-value"
                )
            p_p_adj = min(p_p_value * m, 1.0) if m > 0 else p_p_value
            p_s_adj = min(p_s_value * m, 1.0) if m > 0 else p_s_value
            rows.append({
                "var_a": a,
                "var_b": b,
                "name_a": names.get(a, a),
                "name_b": names.get(b, b),
                "pearson_r": r_p_value,
                "pearson_p": p_p_value,
                "pearson_p_adj_bonferroni": p_p_adj,
                "spearman_r": r_s_value,
                "spearman_p": p_s_value,
                "spearman_p_adj_bonferroni": p_s_adj,
                "pearson_strength": strength_label(abs(r_p_value)),
                "spearman_strength": strength_label(abs(r_s_value)),
                "signif_pearson": p_p_adj < alpha,
                "signif_spearman": p_s_adj < alpha,
                "max_abs_corr": max(abs(r_p_value), abs(r_s_value)),
            })
        except _CORRELATION_ERRORS as exc:
            failed_pairs.append({
                "var_a": a,
                "var_b": b,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            print(f"[ERROR] Correlation error {a} vs {b}: {exc}")

    stats_df = pd.DataFrame(rows)
    pairs_eligible = m - len(constant_pairs)
    meta: dict[str, object] = {
        "n": n,
        "pairs_calculated": len(rows),
        "pairs_total": m,
        "pairs_eligible": pairs_eligible,
        "pairs_excluded_constant": len(constant_pairs),
        "pairs_failed": len(failed_pairs),
        "constant_pairs": constant_pairs,
        "failed_pairs": failed_pairs,
        "pair_table_complete": len(rows) == pairs_eligible and not failed_pairs,
        "alpha": alpha,
        "p_adjustment": "bonferroni",
        "alpha_bonferroni": alpha_bonf,
        "significance_rule": "significant if p_adj_bonferroni < alpha",
        "columns_valid": columns,
        "names": names,
        "square_matrices_requested": True,
        "square_matrices_required_for_publication": True,
    }

    if stats_df.empty:
        meta["square_matrices_complete"] = False
        meta["matrix_status"] = {
            method: {"status": "not_attempted", "error": None}
            for method in ("pearson", "spearman")
        }
        return None, None, stats_df, meta

    matrices: dict[str, pd.DataFrame | None] = {}
    matrix_generation: dict[str, dict[str, str | None]] = {}
    for method in ("pearson", "spearman"):
        try:
            matrices[method] = _matrix_correlation(
                df, columns, method, constant_columns,
            )
            matrix_generation[method] = {"status": "complete", "error": None}
        except _CORRELATION_ERRORS as exc:
            matrices[method] = None
            matrix_generation[method] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[ERROR] {method.title()} matrix correlation error: {exc}")
    pearson_corr = matrices["pearson"]
    spearman_corr = matrices["spearman"]
    meta["matrix_status"] = matrix_generation
    meta["square_matrices_complete"] = (
        pearson_corr is not None and spearman_corr is not None
    )

    return pearson_corr, spearman_corr, stats_df, meta


def _validate_complete_result(
    pearson_corr: pd.DataFrame | None,
    spearman_corr: pd.DataFrame | None,
    stats_df: pd.DataFrame,
    meta: dict[str, object],
) -> None:
    _validate_complete_pair_table(stats_df, meta)
    if (
        meta.get("square_matrices_complete") is not True
        or pearson_corr is None
        or spearman_corr is None
    ):
        raise CorrelationValidationError("square correlation matrix generation failed")


def _validated_count(meta: Mapping[str, object], key: str) -> int:
    value = meta.get(key)
    if type(value) is not int or value < 0:
        raise CorrelationValidationError(f"invalid {key} count")
    return value


def _validate_complete_pair_table(
    stats_df: pd.DataFrame,
    meta: Mapping[str, object],
) -> None:
    """Require one finite row for every nonconstant descriptor pair."""
    columns_object = meta.get("columns_valid")
    if (
        not isinstance(columns_object, list)
        or len(columns_object) < 2
        or not all(isinstance(column, str) and column for column in columns_object)
        or len(set(columns_object)) != len(columns_object)
    ):
        raise CorrelationValidationError("invalid descriptor identities")
    columns = [column for column in columns_object if isinstance(column, str)]
    expected_total = len(columns) * (len(columns) - 1) // 2
    pairs_total = _validated_count(meta, "pairs_total")
    pairs_eligible = _validated_count(meta, "pairs_eligible")
    pairs_excluded = _validated_count(meta, "pairs_excluded_constant")
    pairs_calculated = _validated_count(meta, "pairs_calculated")
    pairs_failed = _validated_count(meta, "pairs_failed")
    if (
        stats_df.empty
        or meta.get("pair_table_complete") is not True
        or pairs_total != expected_total
        or pairs_excluded + pairs_eligible != pairs_total
        or pairs_calculated + pairs_failed != pairs_eligible
        or pairs_failed != 0
        or pairs_calculated != len(stats_df)
    ):
        raise CorrelationValidationError(
            "eligible-pair correlation table is incomplete or inconsistent"
        )

    failures = meta.get("failed_pairs")
    exclusions = meta.get("constant_pairs")
    if failures != [] or not isinstance(exclusions, list):
        raise CorrelationValidationError(
            "correlation failure or exclusion records are inconsistent"
        )
    excluded_pairs: set[tuple[str, str]] = set()
    for exclusion in exclusions:
        if not isinstance(exclusion, dict):
            raise CorrelationValidationError("invalid constant-pair record")
        a = exclusion.get("var_a")
        b = exclusion.get("var_b")
        if (
            not isinstance(a, str)
            or not isinstance(b, str)
            or a == b
            or a not in columns
            or b not in columns
            or exclusion.get("reason") != "constant_input"
        ):
            raise CorrelationValidationError("invalid constant-pair identity")
        excluded_pairs.add(_pair_key(a, b))
    if len(excluded_pairs) != pairs_excluded:
        raise CorrelationValidationError("constant-pair count is inconsistent")

    required = {
        "var_a", "var_b", "pearson_r", "pearson_p",
        "pearson_p_adj_bonferroni", "spearman_r", "spearman_p",
        "spearman_p_adj_bonferroni",
    }
    if not required.issubset(stats_df.columns):
        raise CorrelationValidationError(
            f"correlation table is missing columns: {required - set(stats_df.columns)}"
        )
    actual_pairs: set[tuple[str, str]] = set()
    for a, b in zip(stats_df["var_a"], stats_df["var_b"]):
        if (
            not isinstance(a, str)
            or not isinstance(b, str)
            or a == b
            or a not in columns
            or b not in columns
        ):
            raise CorrelationValidationError("invalid correlation-pair identity")
        actual_pairs.add(_pair_key(a, b))
    if len(actual_pairs) != len(stats_df):
        raise CorrelationValidationError("duplicate correlation-pair identity")
    expected_pairs = {
        _pair_key(a, b) for a, b in itertools.combinations(columns, 2)
    } - excluded_pairs
    if actual_pairs != expected_pairs:
        raise CorrelationValidationError(
            "correlation table does not contain every eligible descriptor pair"
        )
    numeric = stats_df[[
        "pearson_r", "pearson_p", "pearson_p_adj_bonferroni",
        "spearman_r", "spearman_p", "spearman_p_adj_bonferroni",
    ]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise CorrelationValidationError(
            "correlation table contains non-finite numerical results"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _legacy_output_paths(output_dir: Path, prefix: str) -> list[Path]:
    return [
        output_dir / fname
        for fname in (
        "pearson_corr.csv",
        "spearman_corr.csv",
        f"{prefix}_correlation_stats.json",
        f"{prefix}_correlation_stats.txt",
        f"{prefix}_correlation_summary.json",
        "non_correlated_descriptors.txt",
        )
    ]


def _publish_reports(
    tag: str,
    output_dir: Path,
    staged_stats: Path,
    staged_summary: Path,
    prefix: str,
    manifest_metadata: dict[str, object],
) -> None:
    targets = {
        staged_stats: output_dir / staged_stats.name,
        staged_summary: output_dir / staged_summary.name,
    }
    dataset_root = Path(get_dataset_path(tag)) if tag else None
    manifest_paths = (
        [dataset_root / "manifest.json", dataset_root / "workflow_summary.md"]
        if dataset_root is not None else []
    )
    legacy_paths = _legacy_output_paths(output_dir, prefix)
    protected = [*targets.values(), *legacy_paths, *manifest_paths]
    backup_parent = dataset_root.parent if dataset_root is not None else output_dir.parent
    backup_parent.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(
        prefix=".hddflyzer-correlation-backup-",
        dir=backup_parent,
    ))
    backups: dict[Path, Path] = {}
    touched: list[Path] = []
    output_dir_existed = output_dir.exists()
    retain_backup = False
    try:
        for target in protected:
            if target.exists():
                backup = backup_dir / f"{len(backups):03d}-{target.name}"
                shutil.copy2(target, backup)
                backups[target] = backup
        output_dir.mkdir(parents=True, exist_ok=True)
        for source, target in targets.items():
            touched.append(target)
            os.replace(source, target)
        for legacy in legacy_paths:
            if legacy.exists():
                touched.append(legacy)
                legacy.unlink()
        if tag:
            touched.extend(manifest_paths)
            update_manifest(
                tag,
                f"chem.stats.{prefix}",
                [str(target) for target in targets.values()],
                manifest_metadata,
            )
    except BaseException as exc:
        failures: list[str] = []
        retain_backup = bool(touched)
        for target in reversed(touched):
            try:
                if target in backups:
                    os.replace(backups[target], target)
                else:
                    target.unlink(missing_ok=True)
            except BaseException as restore_exc:  # noqa: BLE001 - retain recovery evidence
                failures.append(
                    f"{target}: {type(restore_exc).__name__}: {restore_exc}"
                )
        retain_backup = bool(failures)
        if not output_dir_existed:
            try:
                output_dir.rmdir()
            except OSError:
                pass
        if failures:
            detail = (
                f"; rollback incomplete; recovery directory retained at {backup_dir}; "
                f"restoration failures: {'; '.join(failures)}"
            )
        else:
            detail = "; prior outputs were restored"
        message = f"Correlation publication failed: {exc}{detail}"
        if not isinstance(exc, Exception):
            exc.add_note(message)
            raise
        raise CorrelationPublicationError(message) from exc
    finally:
        if not retain_backup:
            shutil.rmtree(backup_dir, ignore_errors=True)


def save_reports(
    pearson_corr: pd.DataFrame | None,
    spearman_corr: pd.DataFrame | None,
    stats_df: pd.DataFrame,
    meta: dict[str, object],
    output_dir: str,
    prefix: str,
    names: dict[str, str],
    extra_summary: dict[str, object] | None = None,
) -> None:
    """Save one canonical CSV plus one compact JSON summary."""
    _validate_complete_result(pearson_corr, spearman_corr, stats_df, meta)
    destination = Path(output_dir)
    tag = str(meta.get("tag", "") or "")
    staging_parent = Path(get_dataset_path(tag)).parent if tag else destination.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(tempfile.mkdtemp(
        prefix=".hddflyzer-correlation-stage-",
        dir=staging_parent,
    ))
    stats_name = f"{prefix}_correlation_stats.csv"
    summary_name = f"{prefix}_correlation_metadata.json"
    staged_stats = staged_dir / stats_name
    staged_summary = staged_dir / summary_name
    try:
        stats_df.to_csv(staged_stats, index=False)
        reloaded = pd.read_csv(staged_stats)
        if list(reloaded.columns) != list(stats_df.columns) or len(reloaded) != len(stats_df):
            raise CorrelationValidationError(
                "staged correlation table failed schema or row-count validation"
            )
        numeric_columns = [
            "pearson_r", "pearson_p", "pearson_p_adj_bonferroni",
            "spearman_r", "spearman_p", "spearman_p_adj_bonferroni",
            "max_abs_corr",
        ]
        if not np.isfinite(reloaded[numeric_columns].to_numpy(dtype=float)).all():
            raise CorrelationValidationError(
                "staged correlation table contains non-finite results"
            )

        summary: dict[str, object] = {
            "meta": meta,
            "files": {"correlations": stats_name},
            "strongest_pairs_top20": (
                stats_df.sort_values("max_abs_corr", ascending=False)
                .head(20)
                .to_dict(orient="records")
            ),
        }
        if extra_summary:
            summary.update(extra_summary)
        if "source_matrix" in meta:
            summary.update({
                "source_matrix": meta["source_matrix"],
                "artifact_sha256": _sha256_file(staged_stats),
            })
        with staged_summary.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
        with staged_summary.open("r", encoding="utf-8") as stream:
            if json.load(stream) != summary:
                raise CorrelationValidationError(
                    "staged correlation metadata failed round-trip validation"
                )

        manifest_metadata: dict[str, object] = {
            "prefix": prefix,
            "pairs_calculated": meta.get("pairs_calculated"),
            "source_matrix": meta.get("source_matrix"),
            "artifact_sha256": _sha256_file(staged_stats),
        }
        _publish_reports(
            tag,
            destination,
            staged_stats,
            staged_summary,
            prefix,
            manifest_metadata,
        )
    finally:
        shutil.rmtree(staged_dir, ignore_errors=True)

    stats_path = destination / stats_name
    summary_path = destination / summary_name
    print(f"[OK] Correlations saved: {stats_path}")
    print(f"[OK] Summary saved     : {summary_path}")


def find_weak_correlations(
    stats_df: pd.DataFrame,
    valid_columns: list[str],
    names: dict[str, str],
) -> list[dict]:
    """Return descriptors with all pairwise correlations below threshold."""
    if stats_df.empty:
        return []

    max_corr = {c: 0.0 for c in valid_columns}
    for _, row in stats_df.iterrows():
        a, b = row["var_a"], row["var_b"]
        val = max(abs(row["pearson_r"]), abs(row["spearman_r"]))
        if a in max_corr:
            max_corr[a] = max(max_corr[a], val)
        if b in max_corr:
            max_corr[b] = max(max_corr[b], val)

    non_corr = [
        {"descriptor": c, "name": names.get(c, c), "max_correlation": v}
        for c, v in sorted(max_corr.items(), key=lambda item: item[1])
        if v < NONCORR_THRESHOLD
    ]
    print(f"[INFO] Non-correlated descriptors: {len(non_corr)}")
    return non_corr


def run_base_stats(tag: str) -> bool:
    """
    Run BASE descriptor correlation analysis for a tag.

    Reads  : results/{tag}/features/full/features_*.csv
    Writes : results/{tag}/features/correlations/base_correlation_stats.csv
             results/{tag}/features/correlations/base_correlation_metadata.json
    """
    df, matrix = _load_features_with_identity(tag)
    output_dir = get_path("base_correlation", tag)

    base_columns, base_names = load_descriptor_config(
        excluded_categories=EXCLUDED_CATEGORIES,
        excluded_descriptors=EXCLUDED_DESCRIPTORS,
    )

    missing = [c for c in base_columns if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        return False

    sub = df[base_columns].copy()
    for c in base_columns:
        if not pd.api.types.is_numeric_dtype(sub[c]):
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=base_columns)

    if len(sub) < 3:
        print("[ERROR] Too few rows after cleaning.")
        return False

    zero_vars = get_zero_variance_descriptors(sub)
    valid_columns = [c for c in base_columns if c not in zero_vars]
    print(f"[INFO] {len(sub)} rows | {len(valid_columns)} valid columns")

    pearson, spearman, stats_df, meta = calculate_correlations(
        sub, valid_columns, base_names
    )
    try:
        _validate_complete_result(pearson, spearman, stats_df, meta)
    except CorrelationValidationError as exc:
        print(f"[ERROR] Correlation calculation is not publishable: {exc}")
        return False

    meta["columns_original"] = base_columns
    meta["columns_excluded"] = list(set(base_columns) - set(valid_columns))
    meta["tag"] = tag
    meta["source_matrix"] = matrix

    non_corr = find_weak_correlations(stats_df, valid_columns, base_names)
    try:
        save_reports(
            pearson,
            spearman,
            stats_df,
            meta,
            output_dir,
            "base",
            base_names,
            extra_summary={
                "non_correlated_threshold": NONCORR_THRESHOLD,
                "non_correlated_descriptors": non_corr,
            },
        )
    except (CorrelationPublicationError, CorrelationValidationError) as exc:
        print(f"[ERROR] {exc}")
        return False
    return True


def run_hddf_stats(tag: str) -> bool:
    """
    Run HDDF descriptor correlation analysis for a tag.

    Reads  : results/{tag}/features/full/features_*.csv
    Writes : results/{tag}/features/correlations/hddf_correlation_stats.csv
             results/{tag}/features/correlations/hddf_correlation_metadata.json
    """
    df, matrix = _load_features_with_identity(tag)
    output_dir = get_path("correlation", tag)

    missing = [c for c in HDDF_COLUMNS if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing HDDF columns: {missing}")
        return False

    sub = df[HDDF_COLUMNS].copy()
    for c in HDDF_COLUMNS:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=HDDF_COLUMNS)
    print(f"[INFO] {len(sub)} rows for HDDF analysis")

    pearson, spearman, stats_df, meta = calculate_correlations(
        sub, HDDF_COLUMNS, HDDF_NAMES
    )
    try:
        _validate_complete_result(pearson, spearman, stats_df, meta)
    except CorrelationValidationError as exc:
        print(f"[ERROR] Correlation calculation is not publishable: {exc}")
        return False
    meta["tag"] = tag
    meta["source_matrix"] = matrix

    try:
        save_reports(
            pearson, spearman, stats_df, meta, output_dir, "hddf", HDDF_NAMES,
        )
    except (CorrelationPublicationError, CorrelationValidationError) as exc:
        print(f"[ERROR] {exc}")
        return False
    return True


def main():
    if len(sys.argv) < 3:
        print("Usage: python -m hddflyzer.chem.stats <mode> <tag>")
        print("  mode: base | hddf")
        print("  Examples:")
        print("    python -m hddflyzer.chem.stats base aocd")
        print("    python -m hddflyzer.chem.stats hddf aocd")
        sys.exit(1)

    mode = sys.argv[1].strip().lower()
    tag = sanitize_tag(sys.argv[2])

    if mode == "base":
        ok = run_base_stats(tag)
    elif mode == "hddf":
        ok = run_hddf_stats(tag)
    else:
        print(f"[ERROR] Unknown mode '{mode}'. Use: base | hddf")
        sys.exit(1)

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
