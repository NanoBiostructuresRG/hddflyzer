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

import os
import sys
import warnings
import json
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import DataStructs
from rdkit.Chem import MACCSkeys
from rdkit.Chem.AtomPairs import Pairs, Torsions
from rdkit.Chem import rdFMCS
from rdkit.Chem import rdFingerprintGenerator
from typing import Dict, Optional, Tuple

from hddflyzer.config import get_features_path, get_path
from hddflyzer.data.registry import ensure_registry, load_registry
from hddflyzer.utils.columns import find_smiles_column, find_id_column
from hddflyzer.utils.naming import sanitize_tag
from hddflyzer.io import update_manifest
from hddflyzer.chem.reference_catalog import (
    REFERENCE_MOLECULES,
    USER_REFERENCE_TOKEN,
    list_reference_molecules,
    prompt_reference_name,
    prompt_reference_smiles,
    resolve_reference_name,
)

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
) -> Optional[Dict]:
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

def calculate_fingerprint_similarities(smiles1: str, smiles2: str) -> Dict[str, float]:
    """
    Calculate 7 Tanimoto fingerprint similarities between two molecules.
    Returns zeros for any type that fails.
    """
    _zero = {f"{fp}_tanimoto": 0.0
             for fp in ["morgan", "featmorgan", "atompair",
                        "rdk", "torsion", "layered", "maccs"]}

    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return _zero

    sims = dict(_zero)

    try:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        sims["morgan_tanimoto"] = DataStructs.TanimotoSimilarity(
            gen.GetFingerprint(mol1), gen.GetFingerprint(mol2))
    except Exception as e:
        print(f"[WARN] Morgan fingerprint error: {e}")

    try:
        feat_inv = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        gen_feat = rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=2048,
            atomInvariantsGenerator=feat_inv,
        )
    except AttributeError:
        gen_feat = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, useFeatures=True)
    try:
        sims["featmorgan_tanimoto"] = DataStructs.TanimotoSimilarity(
            gen_feat.GetFingerprint(mol1), gen_feat.GetFingerprint(mol2))
    except Exception as e:
        print(f"[WARN] Feature Morgan fingerprint error: {e}")

    try:
        gen_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
        sims["atompair_tanimoto"] = DataStructs.TanimotoSimilarity(
            gen_ap.GetFingerprint(mol1), gen_ap.GetFingerprint(mol2))
    except Exception:
        try:
            sims["atompair_tanimoto"] = DataStructs.TanimotoSimilarity(
                    Pairs.GetAtomPairFingerprintAsBitVect(mol1),
                    Pairs.GetAtomPairFingerprintAsBitVect(mol2))
        except Exception as e:
            print(f"[WARN] AtomPair fingerprint error: {e}")

    try:
        sims["rdk_tanimoto"] = DataStructs.TanimotoSimilarity(
            Chem.RDKFingerprint(mol1), Chem.RDKFingerprint(mol2))
    except Exception as e:
        print(f"[WARN] RDKFingerprint error: {e}")

    try:
        gen_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
        sims["torsion_tanimoto"] = DataStructs.TanimotoSimilarity(
            gen_tt.GetFingerprint(mol1), gen_tt.GetFingerprint(mol2))
    except Exception:
        try:
            sims["torsion_tanimoto"] = DataStructs.TanimotoSimilarity(
                    Torsions.GetTopologicalTorsionFingerprintAsBitVect(mol1),
                    Torsions.GetTopologicalTorsionFingerprintAsBitVect(mol2))
        except Exception as e:
            print(f"[WARN] Torsion fingerprint error: {e}")

    try:
        sims["layered_tanimoto"] = DataStructs.TanimotoSimilarity(
            Chem.LayeredFingerprint(mol1), Chem.LayeredFingerprint(mol2))
    except Exception as e:
        print(f"[WARN] Layered fingerprint error: {e}")

    try:
        sims["maccs_tanimoto"] = DataStructs.TanimotoSimilarity(
            MACCSkeys.GenMACCSKeys(mol1), MACCSkeys.GenMACCSKeys(mol2))
    except Exception as e:
        print(f"[WARN] MACCS fingerprint error: {e}")

    return sims


# ============================================================
# MCS FEATURES
# ============================================================

def calculate_mcs_features(smiles1: str, smiles2: str) -> Dict:
    """
    Calculate auditable Maximum Common Substructure (MCS) features.

    size_A and size_B are the atom counts used to derive:
    mcs_tanimoto = mcs_size / (size_A + size_B - mcs_size)
    mcs_overlap  = mcs_size / min(size_A, size_B)
    """
    _zero = {
        "size_A": 0,
        "size_B": 0,
        "mcs_size": 0,
        "mcs_tanimoto": 0.0,
        "mcs_overlap": 0.0,
    }

    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return _zero
    n1, n2 = mol1.GetNumAtoms(), mol2.GetNumAtoms()

    try:
        result = rdFMCS.FindMCS([mol1, mol2], timeout=5)
        if not result.smartsString or result.numAtoms == 0:
            return {**_zero, "size_A": n1, "size_B": n2}

        n = result.numAtoms
        return {
            "size_A":       n1,
            "size_B":       n2,
            "mcs_size":     n,
            "mcs_tanimoto": n / (n1 + n2 - n) if (n1 + n2 - n) > 0 else 0.0,
            "mcs_overlap":  n / min(n1, n2) if min(n1, n2) > 0 else 0.0,
        }
    except Exception:
        return {**_zero, "size_A": n1, "size_B": n2}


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
    reference_smiles: Optional[str] = None,
    sampled: bool = False,
) -> bool:
    """
    Calculate molecule-reference similarity features for a given tag.

    Each output row is a dyadic observation: one dataset molecule compared
    against one named reference molecule.
    """
    reference_name = resolve_reference_name(reference_name) or reference_name
    if reference_smiles is None and reference_name not in REFERENCE_MOLECULES:
        print(f"[ERROR] Unknown reference molecule: {reference_name}")
        list_reference_molecules()
        print("Or provide a custom reference with: --reference-smiles SMILES")
        return False
    if reference_smiles is not None and Chem.MolFromSmiles(reference_smiles) is None:
        print(f"[ERROR] Invalid reference SMILES: {reference_smiles}")
        return False

    try:
        compounds_df = _load_feature_input(tag, sampled=sampled)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        return False

    ref_smiles = reference_smiles or REFERENCE_MOLECULES[reference_name]
    out_dir = get_path("reference_features", tag)
    os.makedirs(out_dir, exist_ok=True)

    reference_slug = sanitize_tag(reference_name)
    output_csv = os.path.join(out_dir, f"reference_features_{reference_slug}.csv")
    metadata_path = os.path.join(
        out_dir, f"reference_features_{reference_slug}_metadata.json")

    smiles_col = find_smiles_column(compounds_df)
    id_col = find_id_column(compounds_df)

    print(f"[INFO] Tag: {tag}")
    print(f"[INFO] Reference: {reference_name}")
    print(f"[INFO] Input: registry{' + sampled_ids' if sampled else ''}")

    rows = []
    print("Progress: ", end="", flush=True)
    for idx, (_, row) in enumerate(compounds_df.iterrows()):
        smiles = row[smiles_col]
        features = {
            "molecule_identifier": row[id_col],
            "molecule_smiles": smiles,
            "reference_name": reference_name,
            "reference_smiles": ref_smiles,
        }
        features.update(calculate_fingerprint_similarities(smiles, ref_smiles))
        features.update(calculate_mcs_features(smiles, ref_smiles))
        rows.append(features)

        print("Y", end="", flush=True)
        if (idx + 1) % 50 == 0:
            print(f" {idx + 1}/{len(compounds_df)}")
            if idx + 1 < len(compounds_df):
                print("Progress: ", end="", flush=True)

    if len(compounds_df) % 50 != 0:
        print(f" {len(compounds_df)}/{len(compounds_df)}")

    ref_df = pd.DataFrame(rows).fillna(0).round(REFERENCE_FLOAT_DECIMALS)
    ref_df.to_csv(output_csv, index=False)

    identity_cols = (
        "molecule_identifier", "molecule_smiles",
        "reference_name", "reference_smiles",
    )
    support_cols = ("size_A", "size_B")
    n_feat = len([
        c for c in ref_df.columns
        if c not in identity_cols + support_cols
    ])
    metadata = {
        "tag": tag,
        "feature_scope": "dyadic_reference_similarity",
        "reference": reference_name,
        "reference_source": "custom_smiles" if reference_smiles else "built_in",
        "sampled": bool(sampled),
        "n_pairs": int(len(ref_df)),
        "n_features": int(n_feat),
        "float_decimals": REFERENCE_FLOAT_DECIMALS,
        "support_columns": list(support_cols),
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
        "files": {"csv": os.path.basename(output_csv)},
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    legacy_metadata_path = os.path.join(out_dir, "reference_features_metadata.json")
    if os.path.exists(legacy_metadata_path):
        os.remove(legacy_metadata_path)
    update_manifest(tag, "chem.reference_features", [output_csv, metadata_path], metadata)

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
