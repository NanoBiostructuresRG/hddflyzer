# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for hddflyzer.chem.feature_engineering."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem

from hddflyzer.chem import feature_engineering
from hddflyzer.chem.feature_engineering import (
    FINGERPRINT_COLUMNS,
    FingerprintCalculationError,
    InvalidMolecularInputError,
    MCSCalculationError,
    calculate_fingerprint_similarities,
    calculate_mcs_features,
    prompt_reference_name,
    prompt_reference_smiles,
    resolve_reference_name,
)


class TestReferenceMCS:
    def test_reference_selection_accepts_number_or_name(self):
        assert resolve_reference_name("1") == "rosiglitazone"
        assert resolve_reference_name("rosiglitazone") == "rosiglitazone"
        assert resolve_reference_name("U") == "user_reference"
        assert resolve_reference_name("999") is None

    def test_reference_prompt_accepts_number(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "1")
        assert prompt_reference_name() == "rosiglitazone"

    def test_custom_reference_prompt_accepts_smiles(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "CCO")
        assert prompt_reference_smiles("my_reference") == "CCO"

    def test_fingerprint_names_are_explicit(self):
        result = calculate_fingerprint_similarities("CCO", "CCN")

        assert "rdk_tanimoto" in result
        assert "rdkit_tanimoto" not in result

    def test_mcs_support_columns_make_formulas_auditable(self):
        result = calculate_mcs_features("CCO", "CCN")

        assert {
            "size_A", "size_B", "mcs_size", "mcs_tanimoto", "mcs_overlap",
        }.issubset(result)

        if result["mcs_size"] > 0:
            expected_tanimoto = result["mcs_size"] / (
                result["size_A"] + result["size_B"] - result["mcs_size"]
            )
            expected_overlap = result["mcs_size"] / min(
                result["size_A"], result["size_B"])

            assert result["mcs_tanimoto"] == pytest.approx(expected_tanimoto)
            assert result["mcs_overlap"] == pytest.approx(expected_overlap)


def _successful_fingerprint_result(value: float = 0.25):
    return feature_engineering._FingerprintCalculation(
        values={column: value for column in FINGERPRINT_COLUMNS},
        implementations={column: f"test.{column}" for column in FINGERPRINT_COLUMNS},
        fallback_reasons={},
    )


def _successful_mcs_result(reference_smiles: str):
    size_a = Chem.MolFromSmiles("CCO").GetNumAtoms()
    size_b = Chem.MolFromSmiles(reference_smiles).GetNumAtoms()
    mcs_size = 1
    return feature_engineering._MCSCalculation(
        values={
            "size_A": size_a,
            "size_B": size_b,
            "mcs_size": mcs_size,
            "mcs_tanimoto": mcs_size / (size_a + size_b - mcs_size),
            "mcs_overlap": mcs_size / min(size_a, size_b),
        },
        implementation="test.rdFMCS.FindMCS",
        status="complete",
    )


def _configure_reference_run(monkeypatch, tmp_path: Path) -> Path:
    output_dir = tmp_path / "demo" / "features" / "reference"
    monkeypatch.setattr(
        feature_engineering,
        "_load_feature_input",
        lambda _tag, sampled=False: pd.DataFrame(
            {"identifier": ["mol-1"], "SMILES": ["CCO"]}
        ),
    )
    monkeypatch.setattr(
        feature_engineering,
        "get_path",
        lambda route, _tag, *parts: str(output_dir.joinpath(*parts))
        if route == "reference_features"
        else str(tmp_path / "demo" / route / Path(*parts)),
    )
    return output_dir


class TestReferenceFeatureFailures:
    @pytest.mark.parametrize("bad_smiles", ["", "not a smiles", None])
    def test_invalid_or_empty_molecular_inputs_are_rejected(self, bad_smiles):
        with pytest.raises(InvalidMolecularInputError):
            calculate_fingerprint_similarities(bad_smiles, "CCO")
        with pytest.raises(InvalidMolecularInputError):
            calculate_mcs_features(bad_smiles, "CCO")

    @pytest.mark.parametrize(
        ("call_number", "expected_feature"),
        [
            (1, "morgan_tanimoto"),
            (2, "featmorgan_tanimoto"),
            (4, "rdk_tanimoto"),
            (6, "layered_tanimoto"),
            (7, "maccs_tanimoto"),
        ],
    )
    def test_direct_fingerprint_failures_are_typed_not_zero(
        self,
        monkeypatch,
        call_number,
        expected_feature,
    ):
        original = feature_engineering.DataStructs.TanimotoSimilarity
        calls = 0

        def injected_similarity(fingerprint_a, fingerprint_b):
            nonlocal calls
            calls += 1
            if calls == call_number:
                raise RuntimeError("injected similarity failure")
            return original(fingerprint_a, fingerprint_b)

        monkeypatch.setattr(
            feature_engineering.DataStructs,
            "TanimotoSimilarity",
            injected_similarity,
        )
        with pytest.raises(FingerprintCalculationError) as error:
            calculate_fingerprint_similarities("CCO", "CCN")
        assert error.value.feature == expected_feature

    def test_unexpected_atom_pair_error_does_not_use_legacy_fallback(
        self,
        monkeypatch,
    ):
        original_factory = feature_engineering._fingerprint_factory

        def injected_factory(name):
            if name == "GetAtomPairGenerator":
                def fail_factory(**_kwargs):
                    raise RuntimeError("unexpected atom-pair failure")

                return fail_factory
            return original_factory(name)

        monkeypatch.setattr(
            feature_engineering,
            "_fingerprint_factory",
            injected_factory,
        )
        monkeypatch.setattr(
            feature_engineering.rdMolDescriptors,
            "GetHashedAtomPairFingerprintAsBitVect",
            lambda _molecule, **_kwargs: pytest.fail("legacy atom-pair fallback was used"),
        )
        with pytest.raises(FingerprintCalculationError) as error:
            calculate_fingerprint_similarities("CCO", "CCN")
        assert error.value.feature == "atompair_tanimoto"

    def test_atom_pair_legacy_failure_is_typed_not_zero(self, monkeypatch):
        original_factory = feature_engineering._fingerprint_factory

        def missing_atom_pair_factory(name):
            if name == "GetAtomPairGenerator":
                raise AttributeError(name)
            return original_factory(name)

        monkeypatch.setattr(
            feature_engineering,
            "_fingerprint_factory",
            missing_atom_pair_factory,
        )
        monkeypatch.setattr(
            feature_engineering.rdMolDescriptors,
            "GetHashedAtomPairFingerprintAsBitVect",
            lambda _molecule, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("injected legacy atom-pair failure")
            ),
        )
        with pytest.raises(FingerprintCalculationError) as error:
            calculate_fingerprint_similarities("CCO", "CCN")
        assert error.value.feature == "atompair_tanimoto"
        assert isinstance(error.value.__cause__, RuntimeError)
        assert "injected legacy atom-pair failure" in str(error.value)

    def test_unexpected_torsion_error_does_not_use_legacy_fallback(
        self,
        monkeypatch,
    ):
        original_factory = feature_engineering._fingerprint_factory

        def injected_factory(name):
            if name == "GetTopologicalTorsionGenerator":
                def fail_factory(**_kwargs):
                    raise RuntimeError("unexpected torsion failure")

                return fail_factory
            return original_factory(name)

        monkeypatch.setattr(
            feature_engineering,
            "_fingerprint_factory",
            injected_factory,
        )
        monkeypatch.setattr(
            feature_engineering.rdMolDescriptors,
            "GetHashedTopologicalTorsionFingerprintAsBitVect",
            lambda _molecule, **_kwargs: pytest.fail("legacy torsion fallback was used"),
        )
        with pytest.raises(FingerprintCalculationError) as error:
            calculate_fingerprint_similarities("CCO", "CCN")
        assert error.value.feature == "torsion_tanimoto"

    def test_torsion_legacy_failure_is_typed_not_zero(self, monkeypatch):
        original_factory = feature_engineering._fingerprint_factory

        def missing_torsion_factory(name):
            if name == "GetTopologicalTorsionGenerator":
                raise AttributeError(name)
            return original_factory(name)

        monkeypatch.setattr(
            feature_engineering,
            "_fingerprint_factory",
            missing_torsion_factory,
        )
        monkeypatch.setattr(
            feature_engineering.rdMolDescriptors,
            "GetHashedTopologicalTorsionFingerprintAsBitVect",
            lambda _molecule, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("injected legacy torsion failure")
            ),
        )
        with pytest.raises(FingerprintCalculationError) as error:
            calculate_fingerprint_similarities("CCO", "CCN")
        assert error.value.feature == "torsion_tanimoto"
        assert isinstance(error.value.__cause__, RuntimeError)
        assert "injected legacy torsion failure" in str(error.value)

    def test_verified_legacy_fallbacks_record_reasons(self, monkeypatch):
        expected = calculate_fingerprint_similarities("CCCCCC", "CC(C)CC")
        original_factory = feature_engineering._fingerprint_factory

        def missing_legacy_factories(name):
            if name in {
                "GetAtomPairGenerator",
                "GetTopologicalTorsionGenerator",
            }:
                raise AttributeError(name)
            return original_factory(name)

        monkeypatch.setattr(
            feature_engineering,
            "_fingerprint_factory",
            missing_legacy_factories,
        )
        result = feature_engineering._calculate_fingerprint_result("CCCCCC", "CC(C)CC")

        assert result.fallback_reasons == {
            "atompair_tanimoto": "missing_factory:GetAtomPairGenerator",
            "torsion_tanimoto": (
                "missing_factory:GetTopologicalTorsionGenerator"
            ),
        }
        assert result.implementations["atompair_tanimoto"] == (
            "rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect"
        )
        assert result.implementations["torsion_tanimoto"] == (
            "rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect"
        )
        assert result.values == expected

    def test_feature_morgan_compatibility_fallback_records_reason(
        self,
        monkeypatch,
    ):
        original_factory = feature_engineering._fingerprint_factory
        expected = calculate_fingerprint_similarities("CCO", "CCN")

        def feature_morgan_compatibility_factory(name):
            if name == "GetMorganFeatureAtomInvGen":
                raise AttributeError(name)
            return original_factory(name)

        monkeypatch.setattr(
            feature_engineering,
            "_fingerprint_factory",
            feature_morgan_compatibility_factory,
        )
        result = feature_engineering._calculate_fingerprint_result("CCO", "CCN")

        assert result.fallback_reasons["featmorgan_tanimoto"] == (
            "missing_factory:GetMorganFeatureAtomInvGen"
        )
        assert result.implementations["featmorgan_tanimoto"] == (
            "rdMolDescriptors.GetMorganFingerprintAsBitVect(useFeatures=True)"
        )
        assert result.values == expected

    def test_mcs_provider_exception_is_typed_not_zero(self, monkeypatch):
        monkeypatch.setattr(
            feature_engineering.rdFMCS,
            "FindMCS",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("injected MCS failure")
            ),
        )
        with pytest.raises(MCSCalculationError, match="injected MCS failure"):
            calculate_mcs_features("CCO", "CCN")

    def test_canceled_mcs_result_is_rejected(self, monkeypatch):
        monkeypatch.setattr(
            feature_engineering.rdFMCS,
            "FindMCS",
            lambda *_args, **_kwargs: SimpleNamespace(
                canceled=True,
                smartsString="[#6]",
                numAtoms=1,
            ),
        )
        with pytest.raises(MCSCalculationError, match="canceled or timed out"):
            calculate_mcs_features("CCO", "CCN")

    def test_inconsistent_mcs_result_is_rejected(self, monkeypatch):
        monkeypatch.setattr(
            feature_engineering.rdFMCS,
            "FindMCS",
            lambda *_args, **_kwargs: SimpleNamespace(
                canceled=False,
                smartsString="",
                numAtoms=1,
            ),
        )
        with pytest.raises(MCSCalculationError, match="no SMARTS"):
            calculate_mcs_features("CCO", "CCN")


class TestReferenceFeatureNumerics:
    def test_successful_fingerprint_values_match_provider_calculations(self):
        mol_a = Chem.MolFromSmiles("CCO")
        mol_b = Chem.MolFromSmiles("CCN")
        morgan = feature_engineering.rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=2048,
        )
        feature_morgan = (
            feature_engineering.rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=2048,
                atomInvariantsGenerator=(
                    feature_engineering.rdFingerprintGenerator.
                    GetMorganFeatureAtomInvGen()
                ),
            )
        )
        atom_pair = (
            feature_engineering.rdFingerprintGenerator.GetAtomPairGenerator(
                fpSize=2048
            )
        )
        torsion = (
            feature_engineering.rdFingerprintGenerator.
            GetTopologicalTorsionGenerator(fpSize=2048)
        )
        similarity = feature_engineering.DataStructs.TanimotoSimilarity
        expected = {
            "morgan_tanimoto": similarity(
                morgan.GetFingerprint(mol_a), morgan.GetFingerprint(mol_b)
            ),
            "featmorgan_tanimoto": similarity(
                feature_morgan.GetFingerprint(mol_a),
                feature_morgan.GetFingerprint(mol_b),
            ),
            "atompair_tanimoto": similarity(
                atom_pair.GetFingerprint(mol_a), atom_pair.GetFingerprint(mol_b)
            ),
            "rdk_tanimoto": similarity(
                Chem.RDKFingerprint(mol_a), Chem.RDKFingerprint(mol_b)
            ),
            "torsion_tanimoto": similarity(
                torsion.GetFingerprint(mol_a), torsion.GetFingerprint(mol_b)
            ),
            "layered_tanimoto": similarity(
                Chem.LayeredFingerprint(mol_a), Chem.LayeredFingerprint(mol_b)
            ),
            "maccs_tanimoto": similarity(
                feature_engineering.MACCSkeys.GenMACCSKeys(mol_a),
                feature_engineering.MACCSkeys.GenMACCSKeys(mol_b),
            ),
        }

        actual = calculate_fingerprint_similarities("CCO", "CCN")

        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            assert actual[name] == pytest.approx(value)

    def test_genuine_calculated_fingerprint_zeros_are_preserved(self, monkeypatch):
        monkeypatch.setattr(
            feature_engineering.DataStructs,
            "TanimotoSimilarity",
            lambda _a, _b: 0.0,
        )

        result = calculate_fingerprint_similarities("CCO", "CCN")

        assert result == {column: 0.0 for column in FINGERPRINT_COLUMNS}

    def test_genuine_completed_mcs_no_match_preserves_zeros(self, monkeypatch):
        monkeypatch.setattr(
            feature_engineering.rdFMCS,
            "FindMCS",
            lambda *_args, **_kwargs: SimpleNamespace(
                canceled=False,
                smartsString="",
                numAtoms=0,
            ),
        )

        result = calculate_mcs_features("CCO", "CCN")

        assert result == {
            "size_A": 3,
            "size_B": 3,
            "mcs_size": 0,
            "mcs_tanimoto": 0.0,
            "mcs_overlap": 0.0,
        }


class TestReferenceFeaturePublication:
    def test_explicit_empty_custom_reference_is_rejected(self):
        assert not feature_engineering.run_reference_features(
            "demo", reference_name="custom", reference_smiles=""
        )

    def test_staged_identity_strings_and_calculated_zero_counts(self, tmp_path):
        rows = []
        for identifier in ("001", "NA"):
            rows.append({
                "molecule_identifier": identifier,
                "molecule_smiles": "CCO",
                "reference_name": "custom",
                "reference_smiles": "CCO",
                **dict.fromkeys(FINGERPRINT_COLUMNS, 0.0000001),
                "size_A": 3,
                "size_B": 3,
                "mcs_size": 3,
                "mcs_tanimoto": 1.0,
                "mcs_overlap": 1.0,
            })
        frame = pd.DataFrame(rows, columns=feature_engineering.REFERENCE_OUTPUT_COLUMNS)
        files, metadata = feature_engineering._write_staged_reference_artifacts(
            tmp_path, frame, {}, csv_name="test.csv", metadata_name="test.json"
        )
        reread = pd.read_csv(files["csv"], dtype=str, keep_default_na=False)
        assert reread["molecule_identifier"].tolist() == ["001", "NA"]
        assert metadata["output_table"]["calculated_zero_counts"]["morgan_tanimoto"] == 0

    def test_missing_calculation_is_not_filled_or_published(
        self,
        monkeypatch,
        tmp_path,
    ):
        output_dir = _configure_reference_run(monkeypatch, tmp_path)
        result = _successful_fingerprint_result()
        result.values["morgan_tanimoto"] = float("nan")
        monkeypatch.setattr(
            feature_engineering,
            "_calculate_fingerprint_result",
            lambda _smiles, _reference: result,
        )
        reference_smiles = feature_engineering.REFERENCE_MOLECULES["rosiglitazone"]
        monkeypatch.setattr(
            feature_engineering,
            "_calculate_mcs_result",
            lambda _smiles, _reference: _successful_mcs_result(reference_smiles),
        )
        manifest_calls = []
        monkeypatch.setattr(
            feature_engineering,
            "update_manifest",
            lambda *_args, **_kwargs: manifest_calls.append(True),
        )

        assert not feature_engineering.run_reference_features("demo")
        assert not output_dir.exists()
        assert manifest_calls == []

    def test_publication_failure_restores_artifacts_and_manifest(
        self,
        monkeypatch,
        tmp_path,
    ):
        output_dir = _configure_reference_run(monkeypatch, tmp_path)
        output_dir.mkdir(parents=True)
        csv_path = output_dir / "reference_features_rosiglitazone.csv"
        metadata_path = (
            output_dir / "reference_features_rosiglitazone_metadata.json"
        )
        csv_path.write_bytes(b"previous-csv\n")
        metadata_path.write_bytes(b'{"state":"previous"}\n')
        dataset_root = output_dir.parent.parent
        manifest_path = dataset_root / "manifest.json"
        summary_path = dataset_root / "workflow_summary.md"
        manifest_path.write_bytes(b'{"state":"previous-manifest"}\n')
        summary_path.write_bytes(b"previous summary\n")
        previous = {
            path: path.read_bytes()
            for path in (csv_path, metadata_path, manifest_path, summary_path)
        }

        reference_smiles = feature_engineering.REFERENCE_MOLECULES["rosiglitazone"]
        monkeypatch.setattr(
            feature_engineering,
            "_calculate_fingerprint_result",
            lambda _smiles, _reference: _successful_fingerprint_result(),
        )
        monkeypatch.setattr(
            feature_engineering,
            "_calculate_mcs_result",
            lambda _smiles, _reference: _successful_mcs_result(reference_smiles),
        )

        def fail_manifest(*_args, **_kwargs):
            manifest_path.write_text("changed manifest\n", encoding="utf-8")
            summary_path.write_text("changed summary\n", encoding="utf-8")
            raise OSError("injected manifest failure")

        monkeypatch.setattr(feature_engineering, "update_manifest", fail_manifest)

        assert not feature_engineering.run_reference_features("demo")
        for path, expected in previous.items():
            assert path.read_bytes() == expected

    def test_successful_publication_records_provenance(
        self,
        monkeypatch,
        tmp_path,
    ):
        output_dir = _configure_reference_run(monkeypatch, tmp_path)
        reference_smiles = feature_engineering.REFERENCE_MOLECULES["rosiglitazone"]
        monkeypatch.setattr(
            feature_engineering,
            "_calculate_fingerprint_result",
            lambda _smiles, _reference: _successful_fingerprint_result(0.0),
        )
        monkeypatch.setattr(
            feature_engineering,
            "_calculate_mcs_result",
            lambda _smiles, _reference: _successful_mcs_result(reference_smiles),
        )
        manifest_metadata = []
        monkeypatch.setattr(
            feature_engineering,
            "update_manifest",
            lambda _tag, _operation, _files, metadata: manifest_metadata.append(
                metadata
            ),
        )

        assert feature_engineering.run_reference_features("demo")
        table = pd.read_csv(
            output_dir / "reference_features_rosiglitazone.csv"
        )
        metadata = json.loads(
            (
                output_dir / "reference_features_rosiglitazone_metadata.json"
            ).read_text(encoding="utf-8")
        )
        assert (table.loc[0, list(FINGERPRINT_COLUMNS)] == 0.0).all()
        assert metadata["output_table"]["null_cells"] == 0
        assert metadata["calculation_provenance"]["mcs"]["status_counts"] == {
            "complete": 1
        }
        assert manifest_metadata == [metadata]
