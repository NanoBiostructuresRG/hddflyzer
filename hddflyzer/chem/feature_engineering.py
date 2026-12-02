# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Molecular feature engineering for HDDFlyzer.

Calculates an explicitly configured intrinsic descriptor representation per
compound through the unified descriptor engine. Reference-dependent Tanimoto
and MCS features remain a separate operation because they describe
molecule-reference pairs, not molecules alone.

Usage
-----
    python -m hddflyzer.chem.feature_engineering <tag> --profile-file profile.json
    python -m hddflyzer.chem.feature_engineering <tag> --profile rdkit_2d_complete_registry --diagnostic
    python -m hddflyzer.chem.feature_engineering reference aocd --reference rosiglitazone
"""

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import (
    DataStructs,
    MACCSkeys,
    rdFingerprintGenerator,
    rdFMCS,
    rdMolDescriptors,
)

from hddflyzer.chem.reference_catalog import (
    REFERENCE_MOLECULES,
    USER_REFERENCE_TOKEN,
    list_reference_molecules,
    prompt_reference_name,
    prompt_reference_smiles,
    resolve_reference_name,
)
from hddflyzer.config import get_path
from hddflyzer.data.registry import ensure_registry, load_registry
from hddflyzer.io import update_manifest
from hddflyzer.utils.columns import find_id_column, find_smiles_column
from hddflyzer.utils.naming import sanitize_tag

# Suppress RDKit noise
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


FINGERPRINT_PARAMETERS = {
    "morgan": {"radius": 2, "fpSize": 2048},
    "featmorgan": {"radius": 2, "fpSize": 2048},
    "atompair": {"fpSize": 2048},
    "rdk": {"implementation": "Chem.RDKFingerprint defaults"},
    "torsion": {"fpSize": 2048},
    "layered": {"implementation": "Chem.LayeredFingerprint defaults"},
    "maccs": {"implementation": "MACCSkeys.GenMACCSKeys defaults"},
}

REFERENCE_FLOAT_DECIMALS = 6

FINGERPRINT_COLUMNS = (
    "morgan_tanimoto",
    "featmorgan_tanimoto",
    "atompair_tanimoto",
    "rdk_tanimoto",
    "torsion_tanimoto",
    "layered_tanimoto",
    "maccs_tanimoto",
)
MCS_COLUMNS = ("mcs_size", "mcs_tanimoto", "mcs_overlap")
REFERENCE_IDENTITY_COLUMNS = (
    "molecule_identifier",
    "molecule_smiles",
    "reference_name",
    "reference_smiles",
)
REFERENCE_SUPPORT_COLUMNS = ("size_A", "size_B")
REFERENCE_OUTPUT_COLUMNS = (
    *REFERENCE_IDENTITY_COLUMNS,
    *FINGERPRINT_COLUMNS,
    *REFERENCE_SUPPORT_COLUMNS,
    *MCS_COLUMNS,
)
_PROVIDER_EXCEPTIONS = (
    AttributeError,
    RuntimeError,
    ValueError,
    TypeError,
    OverflowError,
)


class ReferenceFeatureError(RuntimeError):
    """Base class for explicit reference-feature failures."""


class InvalidMolecularInputError(ReferenceFeatureError):
    """Raised when a molecular input is empty, invalid, or atomless."""


class FingerprintCalculationError(ReferenceFeatureError):
    """Raised when one fingerprint similarity cannot be calculated."""

    def __init__(self, feature: str, implementation: str, detail: str):
        self.feature = feature
        self.implementation = implementation
        self.detail = detail
        super().__init__(f"{feature} via {implementation} failed: {detail}")


class MCSCalculationError(ReferenceFeatureError):
    """Raised when a complete, internally consistent MCS is unavailable."""


class ReferenceFeatureValidationError(ReferenceFeatureError):
    """Raised when a reference-feature artifact violates its contract."""


class ReferenceFeaturePublicationError(ReferenceFeatureError):
    """Raised when reference-feature promotion fails or rollback is incomplete."""


@dataclass(frozen=True)
class _FingerprintCalculation:
    values: dict[str, float]
    implementations: dict[str, str]
    fallback_reasons: dict[str, str]


@dataclass(frozen=True)
class _MCSCalculation:
    values: dict[str, int | float]
    implementation: str
    status: str


# ============================================================
# MOLECULAR DESCRIPTORS
# ============================================================

def calculate_molecular_descriptors(
    smiles: str,
    profile,
    *,
    identifier: str = "molecule",
    catalog=None,
    mode="strict",
) -> dict | None:
    """Calculate one explicit ordered descriptor configuration.

    This compatibility projection delegates to the unified descriptor engine.
    It returns None for invalid molecular input and preserves None for any
    non-calculated cell. No configuration is implicit.
    """
    from hddflyzer.chem.descriptor_workflow import resolve_profile_selection
    from hddflyzer.chem.descriptors import (
        DescriptorEngine,
        DescriptorResultStatus,
        build_full_catalog,
    )

    definition, _ = resolve_profile_selection(profile)
    engine = DescriptorEngine(catalog or build_full_catalog())
    result = engine.calculate_molecule(identifier, smiles, definition, mode=mode)
    if not result.valid:
        return None
    return {
        cell.output_name: (
            cell.value
            if cell.status is DescriptorResultStatus.CALCULATED
            else None
        )
        for cell in result.descriptors
    }

# ============================================================
# FINGERPRINT SIMILARITIES
# ============================================================

def _parse_molecular_input(smiles: object, role: str):
    """Return one nonempty RDKit molecule or raise a typed input failure."""

    if not isinstance(smiles, str) or not smiles.strip():
        raise InvalidMolecularInputError(
            f"{role} SMILES must be a nonempty string"
        )
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except _PROVIDER_EXCEPTIONS as exc:
        raise InvalidMolecularInputError(
            f"{role} SMILES parsing failed: {type(exc).__name__}: {exc}"
        ) from exc
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise InvalidMolecularInputError(f"{role} SMILES is invalid or atomless")
    return molecule


def _fingerprint_factory(name: str):
    """Resolve a generator API so compatibility fallback is testable."""

    return getattr(rdFingerprintGenerator, name)


def _checked_tanimoto(
    feature: str,
    implementation: str,
    fingerprints: Callable[[], tuple[object, object]],
) -> float:
    """Calculate one finite Tanimoto value or raise a typed failure."""

    try:
        fingerprint_a, fingerprint_b = fingerprints()
        value = float(
            DataStructs.TanimotoSimilarity(fingerprint_a, fingerprint_b)
        )
    except _PROVIDER_EXCEPTIONS as exc:
        raise FingerprintCalculationError(
            feature,
            implementation,
            f"{type(exc).__name__}: {exc}",
        ) from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise FingerprintCalculationError(
            feature,
            implementation,
            f"invalid Tanimoto value {value!r}",
        )
    return value


def _calculate_fingerprint_result(
    smiles1: object,
    smiles2: object,
) -> _FingerprintCalculation:
    """Calculate fingerprints with implementation and fallback provenance."""

    mol1 = _parse_molecular_input(smiles1, "first molecule")
    mol2 = _parse_molecular_input(smiles2, "second molecule")
    values: dict[str, float] = {}
    implementations: dict[str, str] = {}
    fallback_reasons: dict[str, str] = {}

    morgan_implementation = "rdFingerprintGenerator.GetMorganGenerator"
    try:
        morgan_factory = _fingerprint_factory("GetMorganGenerator")
        morgan = morgan_factory(radius=2, fpSize=2048)
    except _PROVIDER_EXCEPTIONS as exc:
        raise FingerprintCalculationError(
            "morgan_tanimoto",
            morgan_implementation,
            f"{type(exc).__name__}: {exc}",
        ) from exc
    values["morgan_tanimoto"] = _checked_tanimoto(
        "morgan_tanimoto",
        morgan_implementation,
        lambda: (morgan.GetFingerprint(mol1), morgan.GetFingerprint(mol2)),
    )
    implementations["morgan_tanimoto"] = morgan_implementation

    feature_implementation = (
        "rdFingerprintGenerator.GetMorganGenerator(atomInvariantsGenerator)"
    )
    try:
        feature_invariant_factory = _fingerprint_factory(
            "GetMorganFeatureAtomInvGen"
        )
    except AttributeError:
        feature_implementation = (
            "rdMolDescriptors.GetMorganFingerprintAsBitVect(useFeatures=True)"
        )
        fallback_reasons["featmorgan_tanimoto"] = (
            "missing_factory:GetMorganFeatureAtomInvGen"
        )
        feature_fingerprints = lambda: (
            rdMolDescriptors.GetMorganFingerprintAsBitVect(
                mol1, radius=2, nBits=2048, useFeatures=True
            ),
            rdMolDescriptors.GetMorganFingerprintAsBitVect(
                mol2, radius=2, nBits=2048, useFeatures=True
            ),
        )
    else:
        try:
            feature_factory = _fingerprint_factory("GetMorganGenerator")
            feature_morgan = feature_factory(
                radius=2,
                fpSize=2048,
                atomInvariantsGenerator=feature_invariant_factory(),
            )
        except _PROVIDER_EXCEPTIONS as exc:
            raise FingerprintCalculationError(
                "featmorgan_tanimoto",
                feature_implementation,
                f"{type(exc).__name__}: {exc}",
            ) from exc
        feature_fingerprints = lambda: (
            feature_morgan.GetFingerprint(mol1),
            feature_morgan.GetFingerprint(mol2),
        )
    values["featmorgan_tanimoto"] = _checked_tanimoto(
        "featmorgan_tanimoto",
        feature_implementation,
        feature_fingerprints,
    )
    implementations["featmorgan_tanimoto"] = feature_implementation

    atom_pair_implementation = (
        "rdFingerprintGenerator.GetAtomPairGenerator"
    )
    try:
        atom_pair_factory = _fingerprint_factory("GetAtomPairGenerator")
    except AttributeError:
        atom_pair_implementation = (
            "rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect"
        )
        fallback_reasons["atompair_tanimoto"] = (
            "missing_factory:GetAtomPairGenerator"
        )
        atom_pair_fingerprints = lambda: (
            rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol1, nBits=2048),
            rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol2, nBits=2048),
        )
    else:
        try:
            atom_pair = atom_pair_factory(fpSize=2048)
        except _PROVIDER_EXCEPTIONS as exc:
            raise FingerprintCalculationError(
                "atompair_tanimoto",
                atom_pair_implementation,
                f"{type(exc).__name__}: {exc}",
            ) from exc
        atom_pair_fingerprints = lambda: (
            atom_pair.GetFingerprint(mol1),
            atom_pair.GetFingerprint(mol2),
        )
    values["atompair_tanimoto"] = _checked_tanimoto(
        "atompair_tanimoto",
        atom_pair_implementation,
        atom_pair_fingerprints,
    )
    implementations["atompair_tanimoto"] = atom_pair_implementation

    rdk_implementation = "Chem.RDKFingerprint"
    values["rdk_tanimoto"] = _checked_tanimoto(
        "rdk_tanimoto",
        rdk_implementation,
        lambda: (Chem.RDKFingerprint(mol1), Chem.RDKFingerprint(mol2)),
    )
    implementations["rdk_tanimoto"] = rdk_implementation

    torsion_implementation = (
        "rdFingerprintGenerator.GetTopologicalTorsionGenerator"
    )
    try:
        torsion_factory = _fingerprint_factory(
            "GetTopologicalTorsionGenerator"
        )
    except AttributeError:
        torsion_implementation = (
            "rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect"
        )
        fallback_reasons["torsion_tanimoto"] = (
            "missing_factory:GetTopologicalTorsionGenerator"
        )
        torsion_fingerprints = lambda: (
            rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol1, nBits=2048),
            rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol2, nBits=2048),
        )
    else:
        try:
            torsion = torsion_factory(fpSize=2048)
        except _PROVIDER_EXCEPTIONS as exc:
            raise FingerprintCalculationError(
                "torsion_tanimoto",
                torsion_implementation,
                f"{type(exc).__name__}: {exc}",
            ) from exc
        torsion_fingerprints = lambda: (
            torsion.GetFingerprint(mol1),
            torsion.GetFingerprint(mol2),
        )
    values["torsion_tanimoto"] = _checked_tanimoto(
        "torsion_tanimoto",
        torsion_implementation,
        torsion_fingerprints,
    )
    implementations["torsion_tanimoto"] = torsion_implementation

    layered_implementation = "Chem.LayeredFingerprint"
    values["layered_tanimoto"] = _checked_tanimoto(
        "layered_tanimoto",
        layered_implementation,
        lambda: (
            Chem.LayeredFingerprint(mol1),
            Chem.LayeredFingerprint(mol2),
        ),
    )
    implementations["layered_tanimoto"] = layered_implementation

    maccs_implementation = "MACCSkeys.GenMACCSKeys"
    values["maccs_tanimoto"] = _checked_tanimoto(
        "maccs_tanimoto",
        maccs_implementation,
        lambda: (MACCSkeys.GenMACCSKeys(mol1), MACCSkeys.GenMACCSKeys(mol2)),
    )
    implementations["maccs_tanimoto"] = maccs_implementation

    return _FingerprintCalculation(values, implementations, fallback_reasons)


def calculate_fingerprint_similarities(
    smiles1: str,
    smiles2: str,
) -> dict[str, float]:
    """Calculate seven Tanimoto similarities.

    Successful values and public output keys are unchanged. Invalid molecular
    input raises :class:`InvalidMolecularInputError`; provider failures raise
    :class:`FingerprintCalculationError` instead of fabricating numerical
    zeros. Genuine calculated zeros remain valid.
    """

    return _calculate_fingerprint_result(smiles1, smiles2).values


# ============================================================
# MCS FEATURES
# ============================================================

def _calculate_mcs_result(smiles1: object, smiles2: object) -> _MCSCalculation:
    """Calculate a complete and internally consistent MCS result."""

    mol1 = _parse_molecular_input(smiles1, "first molecule")
    mol2 = _parse_molecular_input(smiles2, "second molecule")
    size_a, size_b = mol1.GetNumAtoms(), mol2.GetNumAtoms()
    implementation = "rdFMCS.FindMCS"
    try:
        result = rdFMCS.FindMCS([mol1, mol2], timeout=5)
    except _PROVIDER_EXCEPTIONS as exc:
        raise MCSCalculationError(
            f"{implementation} failed: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        canceled = bool(result.canceled)
        smarts = str(result.smartsString)
        mcs_size = int(result.numAtoms)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise MCSCalculationError(
            f"{implementation} returned an invalid result contract: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if canceled:
        raise MCSCalculationError(
            f"{implementation} was canceled or timed out before completion"
        )
    if mcs_size < 0 or mcs_size > min(size_a, size_b):
        raise MCSCalculationError(
            f"{implementation} returned inconsistent atom count {mcs_size}"
        )
    if mcs_size == 0:
        if smarts:
            raise MCSCalculationError(
                f"{implementation} returned SMARTS for a zero-atom result"
            )
        return _MCSCalculation(
            {
                "size_A": size_a,
                "size_B": size_b,
                "mcs_size": 0,
                "mcs_tanimoto": 0.0,
                "mcs_overlap": 0.0,
            },
            implementation,
            "complete_no_match",
        )
    if not smarts:
        raise MCSCalculationError(
            f"{implementation} returned no SMARTS for {mcs_size} atoms"
        )
    try:
        pattern = Chem.MolFromSmarts(smarts)
    except _PROVIDER_EXCEPTIONS as exc:
        raise MCSCalculationError(
            f"{implementation} returned invalid SMARTS: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if pattern is None or pattern.GetNumAtoms() != mcs_size:
        raise MCSCalculationError(
            f"{implementation} returned inconsistent SMARTS and atom count"
        )

    denominator = size_a + size_b - mcs_size
    if denominator <= 0 or min(size_a, size_b) <= 0:
        raise MCSCalculationError(
            f"{implementation} returned invalid formula support values"
        )
    return _MCSCalculation(
        {
            "size_A": size_a,
            "size_B": size_b,
            "mcs_size": mcs_size,
            "mcs_tanimoto": mcs_size / denominator,
            "mcs_overlap": mcs_size / min(size_a, size_b),
        },
        implementation,
        "complete",
    )


def calculate_mcs_features(smiles1: str, smiles2: str) -> dict[str, int | float]:
    """Calculate auditable Maximum Common Substructure (MCS) features.

    size_A and size_B are the atom counts used to derive:
    mcs_tanimoto = mcs_size / (size_A + size_B - mcs_size)
    mcs_overlap  = mcs_size / min(size_A, size_B)

    Invalid molecular inputs and provider failures raise typed exceptions.
    A genuine completed no-match result preserves the historical zero-valued
    MCS keys. Canceled, partial, or internally inconsistent provider results
    are rejected.
    """

    return _calculate_mcs_result(smiles1, smiles2).values


# ============================================================
# PIPELINE
# ============================================================

def _load_feature_input(tag: str, sampled: bool = False) -> pd.DataFrame:
    """
    Load molecules from the registry.

    When sampled=True, restrict the registry to IDs listed in
    results/{tag}/chemistry/tanimoto/samples/sampled_ids.csv. This is useful for large
    datasets where Tanimoto sampling selects a smaller representative subset.
    If sampling selected every molecule, sampled=True is intentionally
    equivalent to the full registry and does not add analytical value.
    """
    ensure_registry(tag)
    compounds_df = load_registry(tag, valid_only=True).copy()

    if "canonical_smiles" in compounds_df.columns:
        canonical = compounds_df["canonical_smiles"].fillna("").astype(str)
        compounds_df["SMILES"] = canonical.where(
            canonical.str.len() > 0,
            compounds_df["SMILES"],
        )

    if sampled:
        sampled_path = get_path("tanimoto", tag, "samples", "sampled_ids.csv")
        if not os.path.exists(sampled_path):
            raise FileNotFoundError(
                f"Sampled IDs not found: {sampled_path}\n"
                f"Run: hddflyzer chem sampling {tag}"
            )
        sampled_df = pd.read_csv(sampled_path)
        if "id" not in sampled_df.columns:
            raise ValueError("sampled_ids.csv must contain an 'id' column.")
        wanted = set(sampled_df["id"].astype(str))
        compounds_df = compounds_df[
            compounds_df["identifier"].astype(str).isin(wanted)
        ].copy()

    return compounds_df


def _canonical_reference_input_sha256(
    frame: pd.DataFrame,
    id_column: str,
    smiles_column: str,
    reference_name: str,
    reference_smiles: str,
) -> str:
    """Hash the ordered molecular identities used by the calculation."""

    document = {
        "molecules": [
            {
                "identifier": str(row[id_column]),
                "smiles": str(row[smiles_column]),
            }
            for _, row in frame.iterrows()
        ],
        "reference_name": reference_name,
        "reference_smiles": reference_smiles,
    }
    payload = json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reference_calculation_provenance(
    fingerprint_results: list[_FingerprintCalculation],
    mcs_results: list[_MCSCalculation],
) -> dict[str, object]:
    """Summarize implementations, fallbacks, and completion states."""

    fingerprints: dict[str, object] = {}
    for feature in FINGERPRINT_COLUMNS:
        implementations = Counter(
            result.implementations[feature] for result in fingerprint_results
        )
        fallback_reasons = Counter(
            result.fallback_reasons[feature]
            for result in fingerprint_results
            if feature in result.fallback_reasons
        )
        fingerprints[feature] = {
            "implementation_counts": dict(sorted(implementations.items())),
            "fallback_reason_counts": dict(sorted(fallback_reasons.items())),
        }
    return {
        "fingerprints": fingerprints,
        "mcs": {
            "implementation_counts": dict(sorted(Counter(
                result.implementation for result in mcs_results
            ).items())),
            "status_counts": dict(sorted(Counter(
                result.status for result in mcs_results
            ).items())),
        },
    }


def _validate_reference_table(
    frame: pd.DataFrame,
    *,
    expected_rows: int,
    formula_tolerance: float,
) -> None:
    """Validate identity, completeness, ranges, and MCS consistency."""

    if expected_rows <= 0 or len(frame) != expected_rows:
        raise ReferenceFeatureValidationError(
            f"Expected {expected_rows} reference-feature rows; got {len(frame)}"
        )
    if tuple(frame.columns) != REFERENCE_OUTPUT_COLUMNS:
        raise ReferenceFeatureValidationError(
            "Reference-feature columns do not match the publication contract"
        )
    if frame.isna().any().any():
        raise ReferenceFeatureValidationError(
            "Reference-feature table contains missing values"
        )
    for column in REFERENCE_IDENTITY_COLUMNS:
        if any(not str(value).strip() for value in frame[column]):
            raise ReferenceFeatureValidationError(
                f"Reference-feature identity column {column!r} contains an empty value"
            )
    identifiers = frame["molecule_identifier"].map(str)
    if identifiers.duplicated().any():
        raise ReferenceFeatureValidationError(
            "Reference-feature molecule identifiers must be unique"
        )

    numeric_columns = (
        *FINGERPRINT_COLUMNS,
        *REFERENCE_SUPPORT_COLUMNS,
        *MCS_COLUMNS,
    )
    numeric = frame.loc[:, list(numeric_columns)].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if numeric.isna().any().any():
        raise ReferenceFeatureValidationError(
            "Reference-feature table contains non-numeric values"
        )
    if any(
        not math.isfinite(float(value))
        for column in numeric_columns
        for value in numeric[column]
    ):
        raise ReferenceFeatureValidationError(
            "Reference-feature table contains non-finite values"
        )

    for column in REFERENCE_SUPPORT_COLUMNS:
        if (numeric[column] <= 0).any() or ((numeric[column] % 1) != 0).any():
            raise ReferenceFeatureValidationError(
                f"Reference-feature support column {column!r} must contain "
                "positive integers"
            )
    if (numeric["mcs_size"] < 0).any() or (
        (numeric["mcs_size"] % 1) != 0
    ).any():
        raise ReferenceFeatureValidationError(
            "mcs_size must contain non-negative integers"
        )
    if (
        numeric["mcs_size"]
        > numeric.loc[:, list(REFERENCE_SUPPORT_COLUMNS)].min(axis=1)
    ).any():
        raise ReferenceFeatureValidationError(
            "mcs_size exceeds molecular support"
        )

    for index, row in frame.iterrows():
        try:
            molecule = _parse_molecular_input(
                row["molecule_smiles"],
                f"published molecule at row {index}",
            )
            reference = _parse_molecular_input(
                row["reference_smiles"],
                f"published reference at row {index}",
            )
        except InvalidMolecularInputError as exc:
            raise ReferenceFeatureValidationError(str(exc)) from exc
        if int(numeric.loc[index, "size_A"]) != molecule.GetNumAtoms() or int(
            numeric.loc[index, "size_B"]
        ) != reference.GetNumAtoms():
            raise ReferenceFeatureValidationError(
                f"Molecular support values disagree with SMILES at row {index}"
            )

    bounded_columns = (*FINGERPRINT_COLUMNS, "mcs_tanimoto", "mcs_overlap")
    for column in bounded_columns:
        if ((numeric[column] < 0.0) | (numeric[column] > 1.0)).any():
            raise ReferenceFeatureValidationError(
                f"Reference-feature column {column!r} is outside [0, 1]"
            )

    for index, row in numeric.iterrows():
        size_a = int(row["size_A"])
        size_b = int(row["size_B"])
        mcs_size = int(row["mcs_size"])
        expected_tanimoto = mcs_size / (size_a + size_b - mcs_size)
        expected_overlap = mcs_size / min(size_a, size_b)
        if not math.isclose(
            float(row["mcs_tanimoto"]),
            expected_tanimoto,
            rel_tol=0.0,
            abs_tol=formula_tolerance,
        ) or not math.isclose(
            float(row["mcs_overlap"]),
            expected_overlap,
            rel_tol=0.0,
            abs_tol=formula_tolerance,
        ):
            raise ReferenceFeatureValidationError(
                f"MCS formula inconsistency at row {index}"
            )


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one staged artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_reference_json(path: Path, document: object) -> None:
    """Write deterministic JSON while rejecting non-finite values."""

    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(
            document,
            stream,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")


def _write_staged_reference_artifacts(
    staged_dir: Path,
    frame: pd.DataFrame,
    metadata: dict[str, object],
    *,
    csv_name: str,
    metadata_name: str,
) -> tuple[dict[str, Path], dict[str, object]]:
    """Write, reread, and validate staged reference-feature artifacts."""

    rounded = frame.round(REFERENCE_FLOAT_DECIMALS)
    _validate_reference_table(
        rounded,
        expected_rows=len(frame),
        formula_tolerance=0.5 * 10 ** (-REFERENCE_FLOAT_DECIMALS) + 1e-12,
    )
    csv_path = staged_dir / csv_name
    rounded.to_csv(csv_path, index=False, lineterminator="\n")
    reread = pd.read_csv(
        csv_path,
        dtype=dict.fromkeys(REFERENCE_IDENTITY_COLUMNS, str),
        keep_default_na=False,
    )
    for column in REFERENCE_IDENTITY_COLUMNS:
        if reread[column].tolist() != rounded[column].map(str).tolist():
            raise ReferenceFeatureValidationError(
                f"Staged reference-feature identity changed in {column!r}"
            )
    _validate_reference_table(
        reread,
        expected_rows=len(frame),
        formula_tolerance=0.5 * 10 ** (-REFERENCE_FLOAT_DECIMALS) + 1e-12,
    )

    published_metadata = dict(metadata)
    published_metadata["file_byte_sha256"] = {
        csv_name: _sha256_file(csv_path),
    }
    published_metadata["output_table"] = {
        "columns": list(rounded.columns),
        "row_count": len(rounded),
        "null_cells": 0,
        "calculated_zero_counts": {
            column: int((frame[column] == 0.0).sum())
            for column in (*FINGERPRINT_COLUMNS, *MCS_COLUMNS)
        },
    }
    metadata_path = staged_dir / metadata_name
    _strict_reference_json(metadata_path, published_metadata)
    with metadata_path.open("r", encoding="utf-8") as stream:
        reloaded_metadata = json.load(stream)
    if reloaded_metadata != published_metadata:
        raise ReferenceFeatureValidationError(
            "Staged reference-feature metadata failed round-trip validation"
        )
    return {"csv": csv_path, "metadata": metadata_path}, published_metadata


def _publish_reference_artifacts(
    tag: str,
    output_dir: Path,
    staged_dir: Path,
    files: dict[str, Path],
    metadata: dict[str, object],
) -> None:
    """Promote reference artifacts and manifest transactionally."""

    dataset_root = output_dir.parent.parent
    dataset_root.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(
        prefix=".hddflyzer-reference-backup-",
        dir=dataset_root.parent,
    ))
    manifest = dataset_root / "manifest.json"
    summary = dataset_root / "workflow_summary.md"
    legacy_metadata = output_dir / "reference_features_metadata.json"
    targets = {key: output_dir / path.name for key, path in files.items()}
    protected = [*targets.values(), legacy_metadata, manifest, summary]
    backups: dict[Path, Path] = {}
    touched: list[Path] = []
    retain_backups = False
    output_dir_existed = output_dir.exists()
    try:
        for target in protected:
            if target.exists():
                backup = backup_dir / f"{len(backups):03d}-{target.name}"
                shutil.copy2(target, backup)
                backups[target] = backup
        output_dir.mkdir(parents=True, exist_ok=True)
        for key, source in files.items():
            target = targets[key]
            touched.append(target)
            os.replace(source, target)
        if legacy_metadata.exists():
            touched.append(legacy_metadata)
            legacy_metadata.unlink()
        touched.extend((manifest, summary))
        update_manifest(
            tag,
            "chem.reference_features",
            [str(targets["csv"]), str(targets["metadata"])],
            metadata,
        )
    except BaseException as exc:
        failures: list[str] = []
        retain_backups = bool(touched)
        for target in reversed(touched):
            try:
                if target in backups:
                    os.replace(backups[target], target)
                else:
                    target.unlink(missing_ok=True)
            except BaseException as restore_exc:  # noqa: BLE001 - continue rollback
                failures.append(
                    f"{target}: {type(restore_exc).__name__}: {restore_exc}"
                )
        retain_backups = bool(failures)
        if not output_dir_existed:
            try:
                output_dir.rmdir()
            except OSError:
                pass
        if failures:
            message = (
                f"Reference-feature publication failed; rollback incomplete: {exc}. "
                f"Recovery directory retained: {backup_dir}. "
                f"Restoration failures: {'; '.join(failures)}"
            )
        else:
            message = (
                "Reference-feature publication failed and prior outputs were "
                f"restored: {exc}"
            )
        if not isinstance(exc, Exception):
            exc.add_note(message)
            raise
        raise ReferenceFeaturePublicationError(message) from exc
    finally:
        shutil.rmtree(staged_dir, ignore_errors=True)
        if not retain_backups:
            shutil.rmtree(backup_dir, ignore_errors=True)


def run(
    tag: str,
    sampled: bool = False,
    save_pickle: bool = False,
    profile=None,
    *,
    profile_file: str | None = None,
    diagnostic: bool = False,
) -> bool:
    """Calculate and publish one explicitly selected intrinsic representation.

    The first three positional arguments remain compatible. A profile or
    profile_file is now required; strict execution is the default.
    """
    from hddflyzer.chem.descriptor_workflow import run_descriptor_workflow

    return run_descriptor_workflow(
        tag,
        profile=profile,
        profile_file=profile_file,
        sampled=sampled,
        save_pickle=save_pickle,
        diagnostic=diagnostic,
    )

def run_reference_features(
    tag: str,
    reference_name: str = "rosiglitazone",
    reference_smiles: str | None = None,
    sampled: bool = False,
) -> bool:
    """Calculate and transactionally publish reference similarity features.

    Each output row is a dyadic observation: one dataset molecule compared
    against one named reference molecule. Successful numerical values, formulas,
    parameters, and public CSV keys are unchanged. Invalid input, provider
    failure, incomplete MCS results, or artifact-contract failure now fail the
    operation explicitly and preserve the previously current artifacts.
    """
    reference_name = resolve_reference_name(reference_name) or reference_name
    if not isinstance(reference_name, str) or not reference_name.strip():
        print("[ERROR] Reference name must be a nonempty string")
        return False
    if reference_smiles is None and reference_name not in REFERENCE_MOLECULES:
        print(f"[ERROR] Unknown reference molecule: {reference_name}")
        list_reference_molecules()
        print("Or provide a custom reference with: --reference-smiles SMILES")
        return False
    ref_smiles = (
        REFERENCE_MOLECULES[reference_name]
        if reference_smiles is None
        else reference_smiles
    )
    try:
        _parse_molecular_input(ref_smiles, "reference molecule")
    except InvalidMolecularInputError as exc:
        print(f"[ERROR] {exc}")
        return False

    try:
        compounds_df = _load_feature_input(tag, sampled=sampled)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        return False
    if compounds_df.empty:
        print("[ERROR] No valid molecular inputs are available")
        return False

    out_dir = Path(get_path("reference_features", tag))

    reference_slug = sanitize_tag(reference_name)
    csv_name = f"reference_features_{reference_slug}.csv"
    metadata_name = f"reference_features_{reference_slug}_metadata.json"
    output_csv = out_dir / csv_name

    try:
        smiles_col = find_smiles_column(compounds_df)
        id_col = find_id_column(compounds_df)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return False

    print(f"[INFO] Tag: {tag}")
    print(f"[INFO] Reference: {reference_name}")
    print(f"[INFO] Input: registry{' + sampled_ids' if sampled else ''}")

    rows: list[dict[str, object]] = []
    fingerprint_results: list[_FingerprintCalculation] = []
    mcs_results: list[_MCSCalculation] = []
    print("Progress: ", end="", flush=True)
    for idx, (_, row) in enumerate(compounds_df.iterrows()):
        smiles = row[smiles_col]
        identifier = row[id_col]
        if pd.isna(identifier) or not str(identifier).strip():
            print(f"\n[ERROR] Empty molecular identifier at input row {idx}")
            return False
        try:
            fingerprint_result = _calculate_fingerprint_result(
                smiles,
                ref_smiles,
            )
            mcs_result = _calculate_mcs_result(smiles, ref_smiles)
        except ReferenceFeatureError as exc:
            print(
                f"\n[ERROR] Reference-feature calculation failed for "
                f"{identifier!r}: {exc}"
            )
            return False
        features = {
            "molecule_identifier": identifier,
            "molecule_smiles": smiles,
            "reference_name": reference_name,
            "reference_smiles": ref_smiles,
        }
        features.update(fingerprint_result.values)
        features.update(mcs_result.values)
        rows.append(features)
        fingerprint_results.append(fingerprint_result)
        mcs_results.append(mcs_result)

        print("Y", end="", flush=True)
        if (idx + 1) % 50 == 0:
            print(f" {idx + 1}/{len(compounds_df)}")
            if idx + 1 < len(compounds_df):
                print("Progress: ", end="", flush=True)

    if len(compounds_df) % 50 != 0:
        print(f" {len(compounds_df)}/{len(compounds_df)}")

    ref_df = pd.DataFrame(rows, columns=REFERENCE_OUTPUT_COLUMNS)
    try:
        _validate_reference_table(
            ref_df,
            expected_rows=len(compounds_df),
            formula_tolerance=1e-12,
        )
    except ReferenceFeatureValidationError as exc:
        print(f"[ERROR] {exc}")
        return False

    n_feat = len((*FINGERPRINT_COLUMNS, *MCS_COLUMNS))
    metadata: dict[str, object] = {
        "tag": tag,
        "feature_scope": "dyadic_reference_similarity",
        "reference": reference_name,
        "reference_source": "custom_smiles" if reference_smiles else "built_in",
        "sampled": bool(sampled),
        "n_pairs": len(ref_df),
        "n_features": int(n_feat),
        "float_decimals": REFERENCE_FLOAT_DECIMALS,
        "identity_columns": list(REFERENCE_IDENTITY_COLUMNS),
        "support_columns": list(REFERENCE_SUPPORT_COLUMNS),
        "feature_columns": [*FINGERPRINT_COLUMNS, *MCS_COLUMNS],
        "input_canonical_sha256": _canonical_reference_input_sha256(
            compounds_df,
            id_col,
            smiles_col,
            reference_name,
            ref_smiles,
        ),
        "chemistry_backend": {
            "rdkit_available": True,
            "rdkit_version": rdBase.rdkitVersion,
        },
        "descriptor_parameters": {
            "fingerprints": FINGERPRINT_PARAMETERS,
            "mcs": {
                "algorithm": "rdFMCS.FindMCS",
                "timeout_seconds": 5,
                "size_A": "number of atoms in the dataset molecule",
                "size_B": "number of atoms in the reference molecule",
                "mcs_size": "number of atoms in the maximum common substructure",
                "mcs_tanimoto_formula": "mcs_size / (size_A + size_B - mcs_size)",
                "mcs_overlap_formula": "mcs_size / min(size_A, size_B)",
            },
        },
        "calculation_provenance": _reference_calculation_provenance(
            fingerprint_results,
            mcs_results,
        ),
        "failure_contract": {
            "invalid_molecule": "operation_fails_without_publication",
            "provider_error": "operation_fails_without_publication",
            "mcs_incomplete": "operation_fails_without_publication",
            "missing_value": "operation_fails_without_publication",
        },
        "files": {"csv": csv_name, "metadata": metadata_name},
    }

    dataset_root = out_dir.parent.parent
    try:
        dataset_root.parent.mkdir(parents=True, exist_ok=True)
        staged_dir = Path(tempfile.mkdtemp(
            prefix=".hddflyzer-reference-stage-",
            dir=dataset_root.parent,
        ))
    except OSError as exc:
        print(f"[ERROR] Cannot create reference-feature staging area: {exc}")
        return False
    try:
        files, published_metadata = _write_staged_reference_artifacts(
            staged_dir,
            ref_df,
            metadata,
            csv_name=csv_name,
            metadata_name=metadata_name,
        )
        _publish_reference_artifacts(
            tag,
            out_dir,
            staged_dir,
            files,
            published_metadata,
        )
    except (OSError, ValueError, TypeError, ReferenceFeatureError) as exc:
        shutil.rmtree(staged_dir, ignore_errors=True)
        print(f"[ERROR] {exc}")
        return False

    print(f"\n[OK] {len(ref_df)} molecule-reference pairs, {n_feat} features")
    print(f"     CSV : {output_csv}")
    return True


# ============================================================
# CLI
# ============================================================

def _parse_intrinsic_args(args):
    """Parse the closed, noninteractive intrinsic-feature option set."""

    options = {
        "sampled": False,
        "save_pickle": False,
        "diagnostic": False,
        "profile": None,
        "profile_file": None,
    }
    switches = {
        "--sampled": "sampled",
        "--save-pkl": "save_pickle",
        "--diagnostic": "diagnostic",
    }
    values = {"--profile": "profile", "--profile-file": "profile_file"}
    index = 0
    while index < len(args):
        token = args[index]
        if token in switches:
            key = switches[token]
            if options[key]:
                raise ValueError(f"Duplicate intrinsic feature option: {token}")
            options[key] = True
            index += 1
            continue
        if token in values:
            key = values[token]
            if options[key] is not None:
                raise ValueError(f"Duplicate intrinsic feature option: {token}")
            if index + 1 >= len(args) or args[index + 1].startswith("--"):
                raise ValueError(f"Option {token} requires a value")
            options[key] = args[index + 1]
            index += 2
            continue
        raise ValueError(f"Unknown intrinsic feature option: {token}")
    if options["profile"] is not None and options["profile_file"] is not None:
        raise ValueError("--profile and --profile-file are mutually exclusive")
    return options


def main():
    tag = sanitize_tag(sys.argv[1]) if len(sys.argv) > 1 else None
    if tag is None:
        print("Usage: python -m hddflyzer.chem.feature_engineering <tag> (--profile ID | --profile-file PATH) [--sampled] [--save-pkl] [--diagnostic]")
        print("       python -m hddflyzer.chem.feature_engineering reference <tag> [--reference NAME] [--sampled]")
        print("       python -m hddflyzer.chem.feature_engineering reference <tag> --list-references")
        print("Example: python -m hddflyzer.chem.feature_engineering aocd --profile-file profile.json")
        sys.exit(1)

    mode = "features"
    if tag in ("reference", "reference-features", "similarity-features"):
        mode = "reference"
        if len(sys.argv) < 3:
            print("Usage: python -m hddflyzer.chem.feature_engineering reference <tag> [--reference NAME] [--sampled]")
            list_reference_molecules()
            sys.exit(1)
        tag = sanitize_tag(sys.argv[2])
        args = sys.argv[3:]
    else:
        args = sys.argv[2:]

    if mode == "features":
        try:
            options = _parse_intrinsic_args(args)
        except ValueError as exc:
            print(f"[ERROR] {exc}")
            sys.exit(1)
        ok = run(tag, **options)
        if not ok:
            sys.exit(1)
        return

    sampled = "--sampled" in args
    reference_name = None
    reference_smiles = None
    if "--list-references" in args or "list-references" in args:
        list_reference_molecules()
        return
    for i, tok in enumerate(args):
        if tok.startswith("reference="):
            reference_name = tok.split("=", 1)[1]
        elif tok.startswith("reference_smiles="):
            reference_smiles = tok.split("=", 1)[1]
        elif tok == "--reference":
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                reference_name = args[i + 1]
        elif tok == "--reference-smiles" and i + 1 < len(args):
            reference_smiles = args[i + 1]
    if reference_smiles and reference_name is None:
        reference_name = USER_REFERENCE_TOKEN
    elif reference_name is None:
        reference_name = prompt_reference_name()
        if reference_name is None:
            print("[ERROR] No valid reference molecule selected.")
            return
        if reference_name == USER_REFERENCE_TOKEN:
            reference_smiles = prompt_reference_smiles(reference_name)
            if reference_smiles is None:
                print("[ERROR] No SMILES provided for user reference.")
                return
    else:
        resolved = resolve_reference_name(reference_name)
        if resolved is None and reference_smiles is None:
            reference_smiles = prompt_reference_smiles(reference_name)
            if reference_smiles is None:
                print("[ERROR] No SMILES provided for custom reference.")
                return
        reference_name = resolved or reference_name
        if reference_name == USER_REFERENCE_TOKEN and reference_smiles is None:
            reference_smiles = prompt_reference_smiles(reference_name)
            if reference_smiles is None:
                print("[ERROR] No SMILES provided for user reference.")
                return
    run_reference_features(
        tag,
        reference_name=reference_name,
        reference_smiles=reference_smiles,
        sampled=sampled,
    )


if __name__ == "__main__":
    main()
