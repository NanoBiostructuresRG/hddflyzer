# SPDX-License-Identifier: LGPL-3.0-or-later

"""Canonical readers for HDDFlyzer pipeline artifacts."""

import glob
import hashlib
import json
import math
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from hddflyzer.config import get_dataset_path, get_features_path, get_path

FEATURES_FILE = "features.csv"
FEATURES_PICKLE = "features.pkl"
FEATURES_PATTERN = "features_*.csv"
FEATURES_METADATA = "features_metadata.json"
DESCRIPTOR_RESULTS = "descriptor_results.json"
DESCRIPTOR_ATTEMPT_STATUS = "descriptor_attempt_status.json"


class FeatureArtifactValidationError(ValueError):
    """Canonical descriptor artifacts are stale, partial or unverifiable."""


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_intrinsic_feature_path(path: str | Path) -> bool:
    """Identify the intrinsic features directory, not reference/curated tables."""
    parts = tuple(part.lower() for part in str(path).replace("\\", "/").split("/"))
    return any(parts[i:i + 2] == ("features", "full") for i in range(len(parts) - 1))


def _reject_evidence(path: Path) -> None:
    # Local import avoids the existing utils -> io package dependency cycle.
    from hddflyzer.utils.naming import is_descriptor_evidence_path
    if is_descriptor_evidence_path(path) or is_descriptor_evidence_path(path.resolve()):
        raise FeatureArtifactValidationError("Segregated descriptor evidence is not a normal matrix")


def _canonical_digest(document: object) -> str:
    """Match the engine and registry audit canonical JSON convention."""
    return hashlib.sha256(json.dumps(
        document, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _require_contract(condition: bool, message: str) -> None:
    if not condition:
        raise FeatureArtifactValidationError(message)


def _validate_strict_charge_gate(engine: dict, results: dict) -> None:
    """Validate persisted charge-gate evidence without provider execution."""

    from hddflyzer.chem.descriptors.descriptor_diagnostics import (
        PARTIAL_CHARGE_RULE,
        _replay_values,
    )

    require = _require_contract
    charge_ids = PARTIAL_CHARGE_RULE.descriptor_ids
    members = engine["execution_context"]["profile"]["descriptors"]
    selected_positions = tuple(
        position
        for position, member in enumerate(members)
        if member["descriptor_id"] in charge_ids
    )
    if not selected_positions:
        return

    gate = results.get("strict_charge_gate")
    require(
        isinstance(gate, dict),
        "Strict charge gate is missing; regenerate this canonical matrix.",
    )
    assert isinstance(gate, dict)
    context_hash = engine["execution_context_sha256"]
    batch_hash = results["engine_result_canonical_sha256"]
    require(
        gate.get("schema_version") == "1.0"
        and gate.get("rule_id") == PARTIAL_CHARGE_RULE.rule_id
        and gate.get("rule_revision") == PARTIAL_CHARGE_RULE.revision
        and gate.get("decision") == "passed"
        and gate.get("execution_context_sha256") == context_hash
        and gate.get("engine_batch_sha256") == batch_hash,
        "Strict charge gate identity, decision, or engine fingerprints are invalid.",
    )
    evidence = gate.get("cell_evidence")
    probes = gate.get("charge_probes")
    expected = tuple(
        (molecule_position, descriptor_position, molecule, molecule["descriptors"][descriptor_position])
        for molecule_position, molecule in enumerate(engine["molecules"])
        for descriptor_position in selected_positions
    )
    require(
        isinstance(evidence, list)
        and len(evidence) == len(expected)
        and isinstance(probes, list)
        and len(probes) == len(engine["molecules"]),
        "Strict charge gate coverage is missing, duplicated, or excessive.",
    )
    assert isinstance(evidence, list)
    assert isinstance(probes, list)
    require(
        all(isinstance(probe, dict) for probe in probes),
        "Strict charge gate probes are malformed.",
    )
    probe_ids = [probe.get("probe_id") for probe in probes]
    require(
        all(isinstance(probe_id, str) and probe_id for probe_id in probe_ids)
        and len(set(probe_ids)) == len(probe_ids),
        "Strict charge gate probe identities are missing or duplicated.",
    )
    probe_by_id = dict(zip(probe_ids, probes))
    molecule_links: dict[int, str] = {}
    replay_by_probe = {}

    for item, (molecule_position, descriptor_position, molecule, cell) in zip(
        evidence, expected
    ):
        require(isinstance(item, dict), "Strict charge gate cell evidence is malformed.")
        evaluations = item.get("rule_evaluations")
        require(
            item.get("molecule_id") == molecule["identifier"]
            and item.get("molecule_position") == molecule_position
            and item.get("descriptor_position") == descriptor_position
            and item.get("descriptor_result") == cell
            and item.get("execution_context_sha256") == context_hash
            and item.get("engine_batch_sha256") == batch_hash
            and isinstance(evaluations, list)
            and len(evaluations) == 1,
            "Strict charge gate cell identity, ordering, or engine evidence is invalid.",
        )
        evaluation = evaluations[0]
        require(
            isinstance(evaluation, dict)
            and evaluation.get("rule_id") == PARTIAL_CHARGE_RULE.rule_id
            and evaluation.get("rule_revision") == PARTIAL_CHARGE_RULE.revision
            and evaluation.get("evidence_status") == "not_triggered"
            and isinstance(evaluation.get("shared_probe_id"), str)
            and evaluation["shared_probe_id"] in probe_by_id,
            "Strict charge gate requires exactly one linked not_triggered evaluation per cell.",
        )
        probe = probe_by_id[evaluation["shared_probe_id"]]
        probe_id = probe["probe_id"]
        if molecule_position in molecule_links:
            require(
                molecule_links[molecule_position] == probe_id,
                "Strict charge gate must link one unique same-molecule probe.",
            )
        else:
            observations = probe.get("observations")
            replay_values = probe.get("replay_values")
            require(
                probe.get("molecule_position") == molecule_position
                and probe.get("molecule_id") == molecule["identifier"]
                and probe.get("error") is None
                and isinstance(observations, list)
                and len(observations) == molecule["atom_count"]
                and isinstance(replay_values, list)
                and all(isinstance(replay, dict) for replay in replay_values)
                and [replay.get("descriptor_id") for replay in replay_values]
                == list(charge_ids),
                "Strict charge gate probe identity, completeness, or replay order is invalid.",
            )
            require(
                all(
                    isinstance(observation, dict)
                    and observation.get("atom_position") == atom_position
                    and type(observation.get("atomic_number")) is int
                    and observation["atomic_number"] > 0
                    and observation.get("kind") == "finite"
                    and type(observation.get("value")) in (int, float)
                    and math.isfinite(observation["value"])
                    and observation.get("error_detail") is None
                    for atom_position, observation in enumerate(observations)
                ),
                "Strict charge gate requires complete ordered finite charge observations.",
            )
            require(
                all(
                    isinstance(replay, dict)
                    and replay.get("kind") == "finite"
                    and type(replay.get("value")) in (int, float)
                    and math.isfinite(replay["value"])
                    for replay in replay_values
                ),
                "Strict charge gate replay values must be finite and complete.",
            )
            replay_by_id = {replay["descriptor_id"]: replay for replay in replay_values}
            derived = _replay_values(tuple(observation["value"] for observation in observations))
            require(
                [entry.to_dict() for entry in derived] == replay_values,
                "Strict charge gate replay contradicts its atomic observations.",
            )
            molecule_links[molecule_position] = probe_id
            replay_by_probe[probe_id] = replay_by_id
        replay_by_id = replay_by_probe[probe_id]
        require(
            replay_by_id[cell["descriptor_id"]]["value"] == cell["value"],
            "Strict charge gate replay does not equal the original scalar cell.",
        )

    require(
        set(molecule_links.values()) == set(probe_ids),
        "Strict charge gate contains unlinked or missing probes.",
    )


def _validate_strict_documents(metadata: dict, results: dict, attempt: dict) -> None:
    """Check the persisted strict batch, its context and input audit.

    This is internal consistency validation, not authentication or recalculation.
    Matrix cell equality is a separate reader/publication concern.
    """
    require = _require_contract
    require(results["schema_version"] == attempt["schema_version"] == "1.0"
            and results["artifact_type"] == "hddflyzer_descriptor_calculation"
            and results["artifact_status"] == "complete"
            and results["consumer_ready"] is True
            and results["execution_mode"] == "strict",
            "Descriptor result does not identify a complete strict calculation")
    engine = results["engine_result"]
    context = engine["execution_context"]
    require(engine["schema_version"] == context["schema_version"]
            == metadata["engine_schema_version"] == "1.2",
            "Descriptor engine schema mismatch")
    require(_canonical_digest(engine) == results["engine_result_canonical_sha256"],
            "Descriptor engine canonical fingerprint mismatch")
    context_hash = _canonical_digest(context)
    require(context_hash == engine["execution_context_sha256"],
            "Descriptor execution context canonical fingerprint mismatch")
    require(context["execution_mode"] == "strict" and all(
        engine[key] == context[key] for key in (
            "execution_mode", "parsing_policy", "environment", "catalog", "profile",
        )), "Descriptor execution context is inconsistent")
    profile = context["profile"]
    require(profile["executable"] is True and profile["status"] == "executable"
            and metadata["profile"] == {
                "identifier": profile["identifier"], "type": profile["profile_type"],
                "version": profile["version"], "status": profile["status"],
                "fingerprint": profile["fingerprint"],
            }, "Descriptor profile metadata is inconsistent")
    members = profile["descriptors"]
    require(isinstance(members, list) and bool(members), "Empty or invalid descriptor profile")
    columns = [member["output_name"] for member in members]
    ids = [member["descriptor_id"] for member in members]
    require(all(isinstance(name, str) and bool(name.strip()) for name in columns + ids)
            and len(set(ids)) == len(ids) and len(set(columns)) == len(columns)
            and not {"SMILES", "identifier"}.intersection(columns),
            "Invalid or duplicate descriptor profile identity")
    require(metadata["identity_columns"] == ["SMILES", "identifier"]
            and metadata["descriptor_columns"] == columns
            and type(metadata["n_features"]) is int and metadata["n_features"] == len(columns)
            and results["output_table"]["columns"] == ["SMILES", "identifier", *columns]
            and results["output_table"]["null_cells"] == 0,
            "Descriptor table schema contradicts profile")
    audit = results["registry_audit"]
    input_hash = _canonical_digest({k: v for k, v in audit.items() if k != "canonical_sha256"})
    require(input_hash == audit["canonical_sha256"] == results["input_canonical_sha256"]
            == metadata["input_canonical_sha256"], "Descriptor input canonical fingerprint mismatch")
    require(metadata["tag"] == audit["tag"] and metadata["sampled"] is audit["sampled"]
            and type(audit["sampled"]) is bool
            and metadata["selection_provenance"] == results["selection_provenance"],
            "Descriptor selection provenance is inconsistent")
    molecules = engine["molecules"]
    records = audit["records"]
    require(isinstance(molecules, list) and bool(molecules) and isinstance(records, list)
            and len(records) == len(molecules), "Invalid descriptor batch population")
    n = len(molecules)
    require(all(type(value) is int and value == n for value in (
        metadata["n_compounds"], results["output_table"]["row_count"], audit["selected_count"],
    )), "Descriptor batch row count mismatch")
    identifiers = [mol["identifier"] for mol in molecules]
    require(all(isinstance(value, str) and bool(value.strip()) for value in identifiers)
            and len(set(identifiers)) == n and identifiers == audit["selected_identifiers"],
            "Descriptor batch identifiers contradict input selection")
    counts = {"calculated": len(columns), "not_applicable": 0, "unavailable": 0,
              "calculation_error": 0, "non_finite": 0, "invalid_molecule": 0}
    total_zeros = 0
    for mol, record in zip(molecules, records):
        require(mol["valid"] is True and mol["invalid_reason"] is None
                and mol["invalid_detail"] is None
                and mol["identifier"] == record["identifier"]
                and isinstance(mol["raw_smiles"], str) and mol["raw_smiles"] == record["engine_smiles"]
                and mol["raw_input_type"] == "str"
                and isinstance(mol["canonical_isomeric_smiles"], str)
                and bool(mol["canonical_isomeric_smiles"])
                and mol["execution_context_sha256"] == context_hash,
                "Descriptor molecule identity or context is inconsistent")
        cells = mol["descriptors"]
        require(isinstance(cells, list) and len(cells) == len(members),
                "Descriptor cell count contradicts profile")
        zeros = 0
        for cell, member in zip(cells, members):
            value = cell["value"]
            require(cell["descriptor_id"] == member["descriptor_id"]
                    and cell["output_name"] == member["output_name"]
                    and cell["parameters"] == cell["parameter_overrides"] == member["parameter_overrides"]
                    and cell["provider_parameter_evidence"] == member["provider_parameter_evidence"]
                    and cell["status"] == cell["reason"] == "calculated"
                    and cell["invocation"] == {"attempted": True, "mode": "strict"}
                    and cell["diagnostic_execution"] is False and cell["error"] is None
                    and cell["unmet_requirements"] == []
                    and cell["catalog_state"]["availability"] == "available"
                    and cell["catalog_state"]["support"] == "supported"
                    and type(value) in (int, float) and math.isfinite(value),
                    "Descriptor cell is not consistent with complete strict calculation")
            zeros += value == 0
        require(mol["status_counts"] == counts and mol["calculated_zero_count"] == zeros,
                "Descriptor molecule summary is inconsistent")
        total_zeros += zeros
    batch_counts = {key: n * value for key, value in counts.items()}
    require(engine["summary"] == {
        "molecule_count": n, "descriptor_count": len(members),
        "cell_count": n * len(members), "status_counts": batch_counts,
        "calculated_zero_count": total_zeros,
    } and metadata["status_counts"] == batch_counts
        and metadata["calculated_zero_count"] == total_zeros,
        "Descriptor batch summary is inconsistent")
    _validate_strict_charge_gate(engine, results)


def validate_features_artifacts(tag: str) -> dict:
    """Validate a normal strict matrix and its authoritative provenance."""
    metadata = validate_feature_path(Path(get_features_path(tag)) / FEATURES_FILE)
    assert metadata is not None
    return metadata


def _read_feature_contract(
    path: Path, *, allow_legacy: bool = False, read_pickle: bool = False,
    staged: bool = False,
) -> tuple[dict | None, pd.DataFrame | None]:
    """Validate documents and CSV cells once; deserialize only trusted pickle."""
    path = Path(path)
    if not staged:
        _reject_evidence(path)
    base = path.parent
    if path.resolve() != base.resolve() / path.name:
        raise FeatureArtifactValidationError("Descriptor artifact must not redirect to another file")
    if allow_legacy and not any((base / name).exists() for name in (
        DESCRIPTOR_RESULTS, DESCRIPTOR_ATTEMPT_STATUS,
    )):
        metadata_path = base / FEATURES_METADATA
        if metadata_path.exists():
            try:
                legacy_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise FeatureArtifactValidationError("Descriptor metadata is unreadable") from exc
            if not isinstance(legacy_metadata, dict):
                raise FeatureArtifactValidationError("Descriptor metadata must be an object")
            if not any(key in legacy_metadata for key in (
                "consumer_ready", "engine_result_canonical_sha256", "execution_mode",
            )):
                return None, None
        else:
            return None, None
    if path.name not in (FEATURES_FILE, FEATURES_PICKLE):
        raise FeatureArtifactValidationError("Only the verified canonical descriptor matrix is consumable")
    paths: dict[str, str | Path] = {
        "csv": os.path.join(base, FEATURES_FILE),
        "metadata": os.path.join(base, FEATURES_METADATA),
        "results": os.path.join(base, DESCRIPTOR_RESULTS),
        "attempt": os.path.join(base, DESCRIPTOR_ATTEMPT_STATUS),
    }
    if path.name == FEATURES_PICKLE:
        paths["pickle"] = path
    for companion in paths.values():
        if not staged:
            _reject_evidence(Path(companion))
    missing = [name for name, path in paths.items() if not os.path.exists(path)]
    if missing:
        raise FeatureArtifactValidationError(
            "Descriptor matrix is legacy/unverified; missing artifacts: "
            + ", ".join(missing)
            + ". Regenerate it with an explicit profile."
        )
    try:
        with open(paths["metadata"], "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        with open(paths["results"], "r", encoding="utf-8") as handle:
            results = json.load(handle)
        with open(paths["attempt"], "r", encoding="utf-8") as handle:
            attempt = json.load(handle)
    except (OSError, ValueError) as exc:
        raise FeatureArtifactValidationError(
            f"Descriptor provenance is unreadable: {exc}"
        ) from exc
    if not all(isinstance(doc, dict) for doc in (metadata, results, attempt)):
        raise FeatureArtifactValidationError("Descriptor provenance must contain JSON objects")
    if (
        metadata.get("schema_version") != "1.0"
        or metadata.get("artifact_status") != "complete"
        or metadata.get("consumer_ready") is not True
        or metadata.get("execution_mode") != "strict"
    ):
        raise FeatureArtifactValidationError(
            "Descriptor metadata does not identify a complete normal strict matrix"
        )
    if (
        attempt.get("latest_strict_attempt") != "complete"
        or attempt.get("consumer_ready") is not True
        or attempt.get("previous_normal_output_is_current") is not True
    ):
        raise FeatureArtifactValidationError(
            "The latest strict descriptor attempt failed; the canonical matrix is stale"
        )
    engine_hash = metadata.get("engine_result_canonical_sha256")
    if not engine_hash or attempt.get("engine_result_canonical_sha256") != engine_hash:
        raise FeatureArtifactValidationError(
            "Descriptor attempt and metadata engine fingerprints do not match"
        )
    if results.get("engine_result_canonical_sha256") != engine_hash:
        raise FeatureArtifactValidationError(
            "Descriptor results and metadata engine fingerprints do not match"
        )
    try:
        expected_hashes = metadata["file_byte_sha256"]
        actual_csv_hash = _file_sha256(paths["csv"])
        if (
            expected_hashes[FEATURES_FILE] != actual_csv_hash
            or results["output_table"]["csv_byte_sha256"] != actual_csv_hash
        ):
            raise FeatureArtifactValidationError("Descriptor CSV byte fingerprint mismatch")
        if expected_hashes[DESCRIPTOR_RESULTS] != _file_sha256(paths["results"]):
            raise FeatureArtifactValidationError("Descriptor result artifact fingerprint mismatch")
        _validate_strict_documents(metadata, results, attempt)
        if path.name == FEATURES_PICKLE and expected_hashes[FEATURES_PICKLE] != _file_sha256(path):
            raise FeatureArtifactValidationError("Descriptor pickle byte fingerprint mismatch")
        csv = pd.read_csv(
            paths["csv"], dtype={"SMILES": str, "identifier": str},
            keep_default_na=False, na_values=[""], float_precision="round_trip",
        )
        _validate_matrix_cells(csv, results["engine_result"])
        if path.name == FEATURES_PICKLE and read_pickle:
            try:
                table = pd.read_pickle(path)
            except Exception as exc:
                raise FeatureArtifactValidationError("Descriptor pickle is unreadable") from exc
            _validate_matrix_cells(table, results["engine_result"])
        else:
            table = csv
    except FeatureArtifactValidationError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError, OSError) as exc:
        raise FeatureArtifactValidationError("Invalid descriptor provenance contract") from exc
    return metadata, table


def _validate_matrix_cells(table: pd.DataFrame, engine: dict) -> None:
    """Compare ordered identity and numeric values to the verified engine batch."""
    members = engine["execution_context"]["profile"]["descriptors"]
    molecules = engine["molecules"]
    expected = ["SMILES", "identifier", *(member["output_name"] for member in members)]
    _require_contract(isinstance(table, pd.DataFrame) and list(table.columns) == expected,
                      "Descriptor table columns do not match ordered profile metadata")
    _require_contract(len(table) == len(molecules) and not table.empty
                      and isinstance(table.index, pd.RangeIndex)
                      and table.index.equals(pd.RangeIndex(len(table))),
                      "Descriptor table row count or index does not match complete metadata")
    for row, (values, molecule) in enumerate(zip(
        table.itertuples(index=False, name=None), molecules,
    )):
        _require_contract(all(isinstance(value, str) for value in values[:2])
                          and values[:2] == (molecule["raw_smiles"], molecule["identifier"]),
                          f"Descriptor table identity mismatch at row {row}")
        for value, cell in zip(values[2:], molecule["descriptors"]):
            # Exact numeric equality, without converting integers to float or
            # accepting booleans, strings, missing values or infinities.
            _require_contract(type(value) in (int, float) and math.isfinite(value)
                              and value == cell["value"],
                              f"Descriptor table value mismatch at row {row}, {cell['output_name']}")


def validate_feature_path(
    path: str | Path, *, allow_legacy: bool = False,
) -> dict | None:
    """Verify a normal CSV and provenance; verify pickle bytes without loading.

    Explicit legacy access never waives a strict attempt's freshness checks.
    Pickle cell validation requires the explicit trust opt-in in read_feature_path.
    """
    metadata, _ = _read_feature_contract(Path(path), allow_legacy=allow_legacy)
    return metadata


def _validate_staged_feature_files(
    directory: Path, metadata: dict, *, engine_sha256: str,
    input_sha256: str, save_pickle: bool,
) -> None:
    """Verify freshly written, private strict artifacts against the live batch.

    This is an internal publication check, not a consumer access path. Only
    the workflow's own newly serialized pickle is deserialized here.
    """
    path = directory / (FEATURES_PICKLE if save_pickle else FEATURES_FILE)
    persisted, _ = _read_feature_contract(path, staged=True, read_pickle=save_pickle)
    _require_contract(persisted == metadata
                      and persisted["engine_result_canonical_sha256"] == engine_sha256
                      and persisted["input_canonical_sha256"] == input_sha256,
                      "Staged descriptor contract contradicts the live calculation")


def read_feature_path(
    path: str | Path, *, allow_pickle: bool = False, allow_legacy: bool = False,
) -> pd.DataFrame:
    """Read a verified intrinsic matrix; pickle requires explicit trust."""
    path = Path(path)
    if path.suffix.lower() == ".pkl" and not allow_pickle:
        raise ValueError(
            "Pickle artifact loading is disabled by default. "
            "Pass allow_pickle=True only for trusted local files."
        )
    metadata, table = _read_feature_contract(
        path, allow_legacy=allow_legacy, read_pickle=allow_pickle,
    )
    if metadata is None:
        return load_df(str(path), allow_pickle=allow_pickle)
    return table

REGISTRY_CSV = "molecules.csv"
NPCLASSIFIER_CSV = "npclassifier.csv"
NPCLASSIFIER_METADATA = "npclassifier_metadata.json"

TANIMOTO_MATRIX = "tanimoto_matrix.npz"
TANIMOTO_IDS = "tanimoto_ids.csv"
TANIMOTO_METADATA = "tanimoto_metadata.json"

SELECTED_FEATURES = "selected_features.txt"
PRUNING_METADATA = "pruning_metadata.json"

EXCLUDED_SIMILARITY_FEATURES = {
    "morgan_tanimoto", "featmorgan_tanimoto", "atompair_tanimoto",
    "rdk_tanimoto", "rdkit_tanimoto", "torsion_tanimoto", "layered_tanimoto",
    "maccs_tanimoto", "mcs_overlap", "mcs_tanimoto", "mcs_size",
}


def _latest(paths: Iterable[str]) -> str:
    paths = list(paths)
    if not paths:
        raise FileNotFoundError("No matching files found.")
    return max(paths, key=os.path.getmtime)


def _select_features_csv(
    tag: str, base_dir: str | None, *, allow_legacy: bool, latest: bool,
) -> str:
    from hddflyzer.utils.naming import validate_tag
    tag = validate_tag(tag)
    base = (Path(get_features_path(tag)) if base_dir is None else
            Path(base_dir) / tag / "features" / "full")
    canonical = base / FEATURES_FILE
    if canonical.exists():
        return str(canonical)
    if not allow_legacy:
        raise FeatureArtifactValidationError(
            "No verified canonical descriptor matrix exists; legacy glob fallback requires allow_legacy=True"
        )
    paths = sorted(glob.glob(str(base / FEATURES_PATTERN)))
    if not paths:
        raise FileNotFoundError(f"No features CSV found: {canonical}")
    return _latest(paths) if latest else paths[0]


def load_features_table(tag: str, *, allow_legacy: bool = False) -> tuple[pd.DataFrame, str]:
    """Load the verified canonical matrix, or explicitly requested legacy CSV."""
    path = _select_features_csv(tag, None, allow_legacy=allow_legacy, latest=True)
    return read_feature_path(path, allow_legacy=allow_legacy), path


def resolve_features_csv(
    tag: str,
    base_dir: str | None = None,
    *,
    allow_legacy: bool = False,
) -> str:
    """Locate the verified canonical CSV; legacy fallback is opt-in."""
    path = _select_features_csv(tag, base_dir, allow_legacy=allow_legacy, latest=False)
    validate_feature_path(path, allow_legacy=allow_legacy)
    return path


def resolve_features_csv_latest(
    tag: str,
    base_dir: str | None = None,
    *,
    allow_legacy: bool = False,
) -> str:
    """Locate the canonical CSV, or latest explicitly requested legacy CSV."""
    path = _select_features_csv(tag, base_dir, allow_legacy=allow_legacy, latest=True)
    validate_feature_path(path, allow_legacy=allow_legacy)
    return path


def load_features(
    tag: str,
    base_dir: str | None = None,
    *,
    allow_legacy: bool = False,
) -> pd.DataFrame:
    """Load a verified matrix from the default or explicitly supplied results root."""
    path = _select_features_csv(tag, base_dir, allow_legacy=allow_legacy, latest=base_dir is None)
    df = read_feature_path(path, allow_legacy=allow_legacy)
    print(f"[INFO] Loading: {path}")
    print(f"[INFO] Loaded {len(df)} rows, {len(df.columns)} columns.")
    return df


def load_df(path: str, allow_pickle: bool = False) -> pd.DataFrame:
    """Load a DataFrame from CSV or PKL based on file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".pkl":
        if not allow_pickle:
            raise ValueError(
                "Pickle loading is disabled by default. Pass "
                "allow_pickle=True only for trusted local files."
            )
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported file format: '{ext}'. Use .csv or .pkl.")


# Canonical products in the statistics/pruning dependency chain. Each pair
# shares a sidecar; parent hashes bind the actual intermediate inputs.
_DERIVED_PRODUCTS: dict[str, tuple[str, str, str | None]] = {
    "base": ("features/correlations/base_correlation_stats.csv",
             "features/correlations/base_correlation_metadata.json", None),
    "hddf": ("features/correlations/hddf_correlation_stats.csv",
             "features/correlations/hddf_correlation_metadata.json", None),
    "pruning": ("features/pruning/selected_features.txt",
                "features/pruning/pruning_metadata.json", "base"),
    "tsne": ("dimred/tsne/pruning/tsne_pruning_coordinates.csv",
             "dimred/tsne/pruning/tsne_pruning_metadata.json", "pruning"),
    "umap": ("dimred/umap/pruning/umap_pruning_coordinates.csv",
             "dimred/umap/pruning/umap_pruning_metadata.json", "pruning"),
}


def _matrix_identity(metadata: dict) -> dict:
    return {
        "engine_result_canonical_sha256": metadata["engine_result_canonical_sha256"],
        "input_canonical_sha256": metadata["input_canonical_sha256"],
        "csv_byte_sha256": metadata["file_byte_sha256"][FEATURES_FILE],
    }


def _load_features_with_identity(tag: str) -> tuple[pd.DataFrame, dict]:
    path = _select_features_csv(tag, None, allow_legacy=False, latest=True)
    metadata, table = _read_feature_contract(Path(path))
    assert metadata is not None
    assert table is not None
    return table, _matrix_identity(metadata)


def _derived_kind(relative: str) -> str | None:
    relative = relative.replace("\\", "/")
    return next((kind for kind, (data, sidecar, _) in _DERIVED_PRODUCTS.items()
                 if relative in (data, sidecar)), None)


def _derived_parent_hashes(root: Path, kind: str) -> dict:
    parent = _DERIVED_PRODUCTS[kind][2]
    assert parent is not None
    data, sidecar, _ = _DERIVED_PRODUCTS[parent]
    return {"data": _file_sha256(root / data), "metadata": _file_sha256(root / sidecar)}


def _derived_provenance(root: Path, kind: str, matrix: dict, *, parent_hashes=None) -> dict:
    data, _, parent = _DERIVED_PRODUCTS[kind]
    provenance = {"source_matrix": matrix, "artifact_sha256": _file_sha256(root / data)}
    if parent is not None:
        provenance["parent_sha256"] = (parent_hashes if parent_hashes is not None
                                       else _derived_parent_hashes(root, kind))
    return provenance


def _require_same_parent(root: Path, kind: str, matrix: dict, parent_hashes: dict) -> None:
    """Do not attribute a calculation to a replacement intermediate."""
    parent = _DERIVED_PRODUCTS[kind][2]
    assert parent is not None
    _validate_derived(root, parent, matrix)
    _require_contract(_derived_parent_hashes(root, kind) == parent_hashes,
                      f"{kind} input changed during calculation; rerun the stage")


def _validate_derived(root: Path, kind: str, matrix: dict) -> dict:
    """Verify a derived product and its upstream chain against the same matrix."""
    data, sidecar, parent = _DERIVED_PRODUCTS[kind]
    try:
        for relative in (data, sidecar):
            path = root / relative
            _reject_evidence(path)
            _require_contract(path.resolve() == root.resolve() / relative,
                              "Derived artifact redirects outside its canonical path")
        if parent is not None:
            _validate_derived(root, parent, matrix)
        document = json.loads((root / sidecar).read_text(encoding="utf-8"))
        expected = _derived_provenance(root, kind, matrix)
        _require_contract(isinstance(document, dict) and all(
            document.get(key) == value for key, value in expected.items()
        ), f"{kind} artifact is stale or unverified; regenerate its dependency chain")
        return document
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise FeatureArtifactValidationError(
            f"{kind} artifact is stale or unverified; regenerate its dependency chain: {exc}"
        ) from exc


def _current_derived_outputs(root: Path, outputs: Iterable[str], *, matrix=None) -> list[str]:
    """Filter inventory without removing historical files or operation records."""
    outputs = list(outputs)
    kinds = {
        kind
        for path in outputs
        if (kind := _derived_kind(path)) is not None
    }
    if not kinds:
        return outputs
    if matrix is None:
        try:
            metadata = validate_feature_path(root / "features/full/features.csv")
            assert metadata is not None
            matrix = _matrix_identity(metadata)
        except (OSError, ValueError, TypeError, KeyError):
            return [path for path in outputs if _derived_kind(path) is None]
    current = set()
    for kind in kinds:
        try:
            _validate_derived(root, kind, matrix)
        except FeatureArtifactValidationError:
            continue
        current.add(kind)
    return [path for path in outputs if _derived_kind(path) in current | {None}]


def _validate_derived_path(path: Path) -> None:
    """Recheck retained semantic artifact paths and direct projection readers."""
    path = Path(path)
    for kind, (data, sidecar, _) in _DERIVED_PRODUCTS.items():
        for relative in (data, sidecar):
            parts = Path(relative).parts
            if path.parts[-len(parts):] == parts:
                root = path.parents[len(parts) - 1]
                metadata = validate_feature_path(root / "features/full/features.csv")
                assert metadata is not None
                matrix = _matrix_identity(metadata)
                _validate_derived(root, kind, matrix)
                return


def _selected_names(path: Path) -> list[str]:
    """Parse the historical text format without declaring it current."""
    if not path.exists():
        raise FileNotFoundError(
            f"Selected features not found: {path}\n"
            "Run pruning first: hddflyzer chem pruning <tag>")

    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    try:
        start = next(i for i, line in enumerate(lines)
                     if line.lower().startswith("total")) + 1
    except StopIteration:
        start = 0

    return list(dict.fromkeys(lines[start:]))


def _load_current_selection(tag: str, table: pd.DataFrame, matrix: dict, excluded=None) -> list[str]:
    root = Path(get_dataset_path(tag))
    metadata = _validate_derived(root, "pruning", matrix)
    selected = _selected_names(root / _DERIVED_PRODUCTS["pruning"][0])
    _require_contract(selected == metadata.get("selected_features")
                      and set(selected).issubset(set(table.columns) - {"SMILES", "identifier"}),
                      "Pruning selection contradicts its metadata or current matrix")
    excluded = set(excluded or [])
    return [name for name in selected if name not in excluded]


def load_selected_features(
    tag: str,
    excluded: Iterable[str] | None = None,
    *,
    allow_legacy=False,
) -> list[str]:
    """Load a current pruning selection; legacy text is explicit and unverified."""
    if allow_legacy and not any(Path(get_features_path(tag), name).exists() for name in (
        FEATURES_FILE, FEATURES_METADATA, DESCRIPTOR_RESULTS, DESCRIPTOR_ATTEMPT_STATUS,
    )) and not Path(get_path("feature_pruning", tag, PRUNING_METADATA)).exists():
        excluded = set(excluded or [])
        return [name for name in _selected_names(Path(get_path("feature_pruning", tag, SELECTED_FEATURES)))
                if name not in excluded]
    table, matrix = _load_features_with_identity(tag)
    return _load_current_selection(tag, table, matrix, excluded)


def load_tanimoto(tag: str) -> tuple[np.ndarray, list[str], str, str]:
    """Load the canonical Tanimoto matrix and aligned compound IDs."""
    base = get_path("tanimoto", tag)
    mat_path = os.path.join(base, TANIMOTO_MATRIX)
    ids_path = os.path.join(base, TANIMOTO_IDS)
    if not os.path.exists(ids_path):
        ids_path = os.path.join(base, "ids.csv")

    for path in (mat_path, ids_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

    data = np.load(mat_path, allow_pickle=False)
    sim = np.clip(np.asarray(data["matrix"], dtype=np.float32), 0.0, 1.0)
    sim = (sim + sim.T) / 2.0
    np.fill_diagonal(sim, 1.0)

    ids_df = pd.read_csv(ids_path)
    id_col = "id" if "id" in ids_df.columns else "identifier"
    ids = ids_df[id_col].astype(str).tolist()
    if len(ids) != sim.shape[0]:
        raise ValueError(
            f"IDs ({len(ids)}) and matrix ({sim.shape[0]}) size mismatch.")

    return sim, ids, mat_path, ids_path


def load_npclassifier_success(tag: str) -> tuple[pd.DataFrame, str]:
    """Load successful NPClassifier annotations."""
    base = get_path("npclassifier", tag)
    path = os.path.join(base, NPCLASSIFIER_CSV)
    if not os.path.exists(path):
        files = glob.glob(os.path.join(base, "npclassifier*.csv"))
        if not files:
            raise FileNotFoundError(f"No NPClassifier CSV in {base}")
        path = min(files)

    df = pd.read_csv(path)
    if "Status" in df.columns:
        df = df[df["Status"] == "Success"].copy()
    df["identifier"] = df["identifier"].astype(str)
    return df, path


def align_tanimoto_with_npclassifier(sim, ids, npc_df):
    """Subset Tanimoto matrix/ids to compounds present in NPClassifier."""
    id_set = set(npc_df["identifier"])
    keep_idx = [i for i, cid in enumerate(ids) if cid in id_set]
    if not keep_idx:
        raise ValueError("No overlap between Tanimoto IDs and NPClassifier IDs.")

    sim_sub = sim[np.ix_(keep_idx, keep_idx)]
    ids_sub = [ids[i] for i in keep_idx]
    npc_map = {cid: i for i, cid in enumerate(npc_df["identifier"])}
    ordered = [npc_map[cid] for cid in ids_sub if cid in npc_map]
    npc_aln = npc_df.iloc[ordered].reset_index(drop=True)
    return sim_sub, ids_sub, npc_aln
