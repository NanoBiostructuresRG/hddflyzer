# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Feature pruning based on high pairwise correlations.

Builds a redundancy graph from base_correlation stats and removes
correlated descriptors, keeping one representative per group.

Usage
-----
    python -m hddflyzer.chem.pruning <tag> [--threshold 0.85]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from hddflyzer.chem.stats import (
    CorrelationValidationError,
    _validate_complete_pair_table,
)
from hddflyzer.config import get_dataset_path, get_path
from hddflyzer.io import update_manifest
from hddflyzer.io.readers import (
    _derived_parent_hashes,
    _derived_provenance,
    _load_features_with_identity,
    _require_same_parent,
    _validate_derived,
)
from hddflyzer.utils.naming import sanitize_tag

DEFAULT_THRESHOLD = 0.80
STATS_FILENAME    = "base_correlation_stats.csv"


class CorrelationArtifactValidationError(ValueError):
    """Raised when a correlation artifact is incomplete or inconsistent."""


def _validate_complete_correlation_artifact(
    stats_df: pd.DataFrame,
    document: dict[str, object],
) -> None:
    """Require a complete, finite row for every eligible descriptor pair."""
    meta_object = document.get("meta")
    if not isinstance(meta_object, dict):
        raise CorrelationArtifactValidationError(
            "Correlation metadata has no pair-completeness record"
        )
    try:
        _validate_complete_pair_table(stats_df, meta_object)
    except CorrelationValidationError as exc:
        raise CorrelationArtifactValidationError(str(exc)) from exc
    if meta_object.get("square_matrices_complete") is not True:
        raise CorrelationArtifactValidationError(
            "Correlation artifact reports incomplete square matrices"
        )


# ============================================================
# GRAPH UTILITIES
# ============================================================

def build_redundant_pairs(stats_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    max_abs = stats_df[["pearson_r", "spearman_r"]].abs().max(axis=1)
    mask = max_abs >= threshold
    pairs = stats_df.loc[mask].copy()
    pairs["max_abs_corr"] = max_abs[mask]
    return pairs.sort_values("max_abs_corr", ascending=False).reset_index(drop=True)


def build_redundancy_graph(pairs: pd.DataFrame) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for _, row in pairs.iterrows():
        a, b = row["var_a"], row["var_b"]
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    return graph


def find_connected_components(graph: dict[str, set[str]]) -> list[set[str]]:
    visited: set[str] = set()
    components = []
    for node in graph:
        if node in visited:
            continue
        stack, component = [node], set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            component.add(cur)
            stack.extend(graph.get(cur, set()) - visited)
        components.append(component)
    return components


def choose_representative(group: set[str], degrees: dict[str, int]) -> str:
    members = sorted(group, key=lambda x: (-degrees.get(x, 0), x))
    return members[0]


def prune_from_correlation_stats(
    stats_df: pd.DataFrame,
    threshold: float,
) -> dict:
    """Prune descriptors from correlation stats and return core summary data."""
    pairs = build_redundant_pairs(stats_df, threshold)
    graph = build_redundancy_graph(pairs)
    comps = find_connected_components(graph)
    degrees = {n: len(nb) for n, nb in graph.items()}
    all_descs = set(stats_df["var_a"]) | set(stats_df["var_b"])

    groups_info = []
    representatives: set[str] = set()
    removed: set[str] = set()

    for gid, comp in enumerate(comps, 1):
        rep = next(iter(comp)) if len(comp) == 1 else choose_representative(comp, degrees)
        others = comp - {rep}
        representatives.add(rep)
        removed.update(others)
        groups_info.append({
            "group_id":       gid,
            "members":        sorted(comp),
            "representative": rep,
            "size":           len(comp),
        })

    # Descriptors never in any redundant pair - keep automatically
    representatives.update(all_descs - set(graph.keys()))

    selected = sorted(representatives)
    removed_features = sorted(removed)

    return {
        "threshold": threshold,
        "n_all_descriptors": len(all_descs),
        "n_selected": len(selected),
        "n_removed": len(removed_features),
        "n_redundant_pairs": len(pairs),
        "n_redundancy_groups": len(comps),
        "selected_features": selected,
        "removed_features": removed_features,
        "groups": groups_info,
        "redundant_pairs": pairs.to_dict(orient="records"),
    }


# ============================================================
# MAIN LOGIC
# ============================================================

def run(tag: str, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """
    Perform feature pruning for a tag.

    Reads  : results/{tag}/features/correlations/base_correlation_stats.csv
    Writes : results/{tag}/features/pruning/
               selected_features.txt
               pruning_metadata.json
    """
    stats_path = get_path("base_correlation", tag, STATS_FILENAME)
    if not os.path.exists(stats_path):
        print(f"[ERROR] Stats file not found: {stats_path}")
        print("  Run base stats first: python -m hddflyzer.chem.stats base <tag>")
        return False

    root = Path(get_dataset_path(tag))
    try:
        table, matrix = _load_features_with_identity(tag)
        correlation_metadata = _validate_derived(root, "base", matrix)
        parent_hashes = _derived_parent_hashes(root, "pruning")
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return False
    try:
        stats_df = pd.read_csv(stats_path)
        _validate_complete_correlation_artifact(stats_df, correlation_metadata)
    except (OSError, TypeError, ValueError) as exc:
        print(f"[ERROR] Correlation artifact is not consumable: {exc}")
        return False

    if not (set(stats_df["var_a"]) | set(stats_df["var_b"])).issubset(
        set(table.columns) - {"SMILES", "identifier"}
    ):
        print("[ERROR] Statistics contain descriptors absent from the current matrix.")
        return False

    print(f"[INFO] Tag: {tag} | Threshold: |r| >= {threshold:.2f}")

    summary = {
        "tag": tag,
        **prune_from_correlation_stats(stats_df, threshold),
    }

    print(f"[INFO] Redundant pairs: {summary['n_redundant_pairs']}")
    print(f"[INFO] Redundancy groups: {summary['n_redundancy_groups']}")

    try:
        _require_same_parent(root, "pruning", matrix, parent_hashes)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return False

    output_dir = get_path("feature_pruning", tag)
    os.makedirs(output_dir, exist_ok=True)

    for stale in ("redundant_pairs.csv", "pruning_groups.json", "removed_features.txt"):
        stale_path = os.path.join(output_dir, stale)
        if os.path.exists(stale_path):
            os.remove(stale_path)

    legacy_summary = os.path.join(output_dir, "pruning_summary.json")
    if os.path.exists(legacy_summary):
        os.remove(legacy_summary)
    metadata_path = os.path.join(output_dir, "pruning_metadata.json")
    with open(os.path.join(output_dir, "selected_features.txt"), "w", encoding="utf-8") as f:
        f.write("SELECTED FEATURES (non-pruned)\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Tag: {tag}\nThreshold: |r| >= {threshold:.2f}\n")
        f.write(f"Total: {summary['n_selected']}\n\n")
        for feat in summary["selected_features"]:
            f.write(f"{feat}\n")
    summary.update(_derived_provenance(root, "pruning", matrix, parent_hashes=parent_hashes))
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    update_manifest(
        tag,
        "chem.pruning",
        [os.path.join(output_dir, "selected_features.txt"), metadata_path],
        {
            "threshold": threshold,
            "n_selected": summary["n_selected"],
            "n_removed": summary["n_removed"],
            "source_matrix": matrix,
        },
    )

    print("\n[SUMMARY]")
    print(f"  All descriptors : {summary['n_all_descriptors']}")
    print(f"  Selected        : {summary['n_selected']}")
    print(f"  Removed         : {summary['n_removed']}")
    print(f"  Output          : {output_dir}/")
    return True


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Feature pruning based on high pairwise correlations.")
    parser.add_argument("tag", type=str, help="Dataset tag (e.g. aocd)")
    parser.add_argument("--threshold", "-t", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Redundancy threshold (default: {DEFAULT_THRESHOLD})")
    args = parser.parse_args()

    tag = sanitize_tag(args.tag)
    if not (0 < args.threshold <= 1):
        print("[ERROR] Threshold must be in (0, 1].")
        sys.exit(1)

    if not run(tag, args.threshold):
        sys.exit(1)


if __name__ == "__main__":
    main()
