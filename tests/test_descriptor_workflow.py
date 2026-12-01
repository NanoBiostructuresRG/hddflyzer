# SPDX-License-Identifier: LGPL-3.0-or-later

"""End-to-end tests for explicit intrinsic descriptor workflow integration."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from rdkit import rdBase

from hddflyzer import cli
from hddflyzer.chem import descriptor_workflow as workflow
from hddflyzer.chem import feature_engineering
from hddflyzer.chem.descriptor_workflow import (
    ATTEMPT_STATUS_FILENAME,
    RESULTS_FILENAME,
    load_feature_inputs,
    run_descriptor_workflow,
)
from hddflyzer.chem.descriptors import (
    DescriptorEngine,
    ExecutionMode,
    MoleculeInput,
    ProfileStatus,
    build_full_catalog,
    load_profile_file,
    make_custom_profile,
)
from hddflyzer.config import get_dataset_path, get_features_path, get_path, settings
from hddflyzer.io import (
    FeatureArtifactValidationError,
    load_features_table,
    update_manifest,
)


@pytest.fixture
def workflow_root(monkeypatch, tmp_path):
    root = tmp_path / "results"
    monkeypatch.setattr(settings, "RESULTS_DIR", str(root))
    return root


def _write_registry(tag="synthetic", rows=None):
    rows = rows or [
        ("001", "CCO"),
        ("NA", "c1ccccc1"),
        ("charged", "C[N+](C)(C)C"),
        ("salt", "CC(=O)[O-].[Na+]"),
        ("stereo", "C[C@H](O)C(=O)O"),
    ]
    path = Path(get_path("registry", tag, "molecules.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "identifier": identifier,
            "SMILES": smiles,
            "canonical_smiles": smiles,
            "valid_smiles": True,
            "mol_parse_status": "valid",
            "source_row": index,
        }
        for index, (identifier, smiles) in enumerate(rows)
    ]).to_csv(path, index=False, lineterminator="\n")
    return path


def _profile(order=("MW", "RingCount")):
    return make_custom_profile(
        order,
        identifier="investigator_fixture",
        version="1.0",
        status=ProfileStatus.EXECUTABLE,
    )


def test_strict_api_publishes_complete_ordered_artifacts(workflow_root):
    _write_registry()
    profile = _profile()

    assert run_descriptor_workflow("synthetic", profile=profile, save_pickle=True)

    frame, csv_path = load_features_table("synthetic")
    assert list(frame.columns) == ["SMILES", "identifier", "MW", "RingCount"]
    assert frame["identifier"].tolist() == ["001", "NA", "charged", "salt", "stereo"]
    assert pd.api.types.is_numeric_dtype(frame["MW"])
    assert frame.loc[0, "MW"] == pytest.approx(46.069)
    assert frame.loc[0, "RingCount"] == 0
    base = Path(get_features_path("synthetic"))
    assert (base / "features.pkl").exists()
    results = json.loads((base / RESULTS_FILENAME).read_text(encoding="utf-8"))
    metadata = json.loads((base / "features_metadata.json").read_text(encoding="utf-8"))
    assert results["consumer_ready"] is True
    assert results["execution_mode"] == "strict"
    assert results["selection_provenance"]["characterization_revision"] == "03.2-REV2"
    assert metadata["descriptor_columns"] == ["MW", "RingCount"]
    assert metadata["status_counts"]["calculated"] == 10
    assert metadata["calculated_zero_count"] >= 1

    direct = DescriptorEngine(build_full_catalog()).calculate_batch(
        [MoleculeInput(row.identifier, row.SMILES) for row in frame.itertuples()],
        profile,
    )
    assert [cell.value for cell in direct.molecules[0].descriptors] == pytest.approx(
        frame.loc[0, ["MW", "RingCount"]].tolist()
    )
    assert Path(csv_path) == base / "features.csv"


def test_consecutive_publications_preserve_manifest_history(workflow_root):
    registry = _write_registry(rows=[("A", "CCO")])
    prepare_metadata = {
        "source": "regression fixture",
        "row_count": 1,
    }
    update_manifest(
        "synthetic",
        "data.prepare",
        [str(registry)],
        metadata=prepare_metadata,
    )

    assert run_descriptor_workflow("synthetic", profile=_profile(("MW",)))
    manifest_path = Path(get_dataset_path("synthetic", "manifest.json"))
    first_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prepare_operation, first_features_operation = first_manifest["operations"]
    first_features_metadata = json.loads(
        (Path(get_features_path("synthetic")) / "features_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert first_features_operation["metadata"] == first_features_metadata

    assert run_descriptor_workflow(
        "synthetic", profile=_profile(("RingCount", "MW"))
    )
    second_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    second_features_metadata = json.loads(
        (Path(get_features_path("synthetic")) / "features_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert [
        operation["operation"] for operation in second_manifest["operations"]
    ] == ["data.prepare", "chem.features", "chem.features"]
    assert second_manifest["operations"][0] == prepare_operation
    assert second_manifest["operations"][0]["metadata"] == prepare_metadata
    assert second_manifest["operations"][1] == first_features_operation
    assert second_manifest["operations"][1]["metadata"] == first_features_metadata
    assert second_manifest["operations"][2]["metadata"] == second_features_metadata


def test_compatibility_projection_requires_profile_and_preserves_order(workflow_root):
    with pytest.raises(TypeError):
        feature_engineering.calculate_molecular_descriptors("CCO")

    result = feature_engineering.calculate_molecular_descriptors(
        "CCO", _profile(("RingCount", "MW")), identifier="ethanol"
    )
    assert list(result) == ["RingCount", "MW"]
    assert result == {"RingCount": 0, "MW": pytest.approx(46.069)}


def test_missing_selection_fails_before_engine_invocation(workflow_root, monkeypatch):
    _write_registry()
    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("engine must not be invoked")

    monkeypatch.setattr(DescriptorEngine, "calculate_batch", forbidden)
    assert run_descriptor_workflow("synthetic") is False
    assert called is False
    assert not Path(get_features_path("synthetic")).exists()


def test_named_proposal_fails_before_registry_or_engine(workflow_root, monkeypatch):
    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("engine must not be invoked")

    monkeypatch.setattr(DescriptorEngine, "calculate_batch", forbidden)
    assert run_descriptor_workflow("does-not-exist", profile="rdkit_2d") is False
    assert called is False
    assert not workflow_root.exists()


def test_registry_identity_audit_preserves_string_tokens_and_sample_order(workflow_root):
    _write_registry(rows=[("001", "CCO"), ("NA", "CCN"), ("0003", "CCC")])
    sample = Path(get_path("tanimoto", "synthetic", "samples", "sampled_ids.csv"))
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("id\nNA\n001\n", encoding="utf-8")

    inputs, audit = load_feature_inputs("synthetic", sampled=True)

    assert [item.identifier for item in inputs] == ["NA", "001"]
    assert audit["selection_source"] == "sampled_ids_order"
    assert audit["selected_identifiers"] == ["NA", "001"]
    assert len(audit["canonical_sha256"]) == 64


def test_duplicate_or_missing_sample_ids_fail_explicitly(workflow_root):
    _write_registry(rows=[("A", "CCO"), ("B", "CCN")])
    sample = Path(get_path("tanimoto", "synthetic", "samples", "sampled_ids.csv"))
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("id\nA\nA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_feature_inputs("synthetic", sampled=True)
    sample.write_text("id\nmissing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing registry"):
        load_feature_inputs("synthetic", sampled=True)


def _sample_with_excluded_rows():
    path = _write_registry(rows=[("001", "CCO"), ("NA", "CCC"), ("0003", "C1CC"), ("B", "CCO")])
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[1, "valid_smiles"] = "False"
    frame.loc[1, "mol_parse_status"] = "excluded_by_registry"
    frame.loc[2, "valid_smiles"] = "False"
    frame.loc[2, "mol_parse_status"] = ""
    frame.to_csv(path, index=False)
    sample = Path(get_path("tanimoto", "synthetic", "samples", "sampled_ids.csv"))
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("id\nB\n0003\nNA\n001\n", encoding="utf-8")
    return sample


def test_sample_rejects_all_ineligible_ids_in_requested_order(workflow_root):
    _sample_with_excluded_rows()
    with pytest.raises(workflow.DescriptorWorkflowError, match="ineligible registry identifiers") as exc:
        load_feature_inputs("synthetic", sampled=True)
    message = str(exc.value)
    assert "'0003' (invalid_or_excluded)" in message
    assert "'NA' (excluded_by_registry)" in message
    assert message.index("'0003'") < message.index("'NA'")


@pytest.mark.parametrize("flag", ["False", "0", "no", "", "unknown"])
def test_sample_cannot_reactivate_parseable_exclusion(workflow_root, flag, monkeypatch, capsys):
    sample = _sample_with_excluded_rows()
    sample.write_text("id\nNA\n", encoding="utf-8")
    path = Path(get_path("registry", "synthetic", "molecules.csv"))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[1, "valid_smiles"] = flag
    frame.to_csv(path, index=False)
    def forbidden(*args, **kwargs):
        pytest.fail("ineligible sample must not reach the engine")
    monkeypatch.setattr(DescriptorEngine, "calculate_batch", forbidden)
    assert not run_descriptor_workflow("synthetic", profile=_profile(), sampled=True)
    base = Path(get_features_path("synthetic"))
    assert not (base / "features.csv").exists()
    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert marker["latest_strict_attempt"] == "input_or_calculation_failed"
    assert "'NA' (excluded_by_registry)" in marker["error"]["message"]
    assert "ineligible registry identifiers" in capsys.readouterr().out


def test_eligible_sample_preserves_order_and_registry_exclusion_audit(workflow_root):
    sample = _sample_with_excluded_rows()
    sample.write_text("id\nB\n001\n", encoding="utf-8")
    inputs, audit = load_feature_inputs("synthetic", sampled=True)
    assert [item.identifier for item in inputs] == ["B", "001"]
    assert audit["requested_sample_ids"] == audit["selected_identifiers"] == ["B", "001"]
    assert audit["source_row_count"] == 4
    assert audit["eligible_row_count"] == audit["selected_count"] == 2
    assert audit["excluded_row_count"] == 2
    assert audit["excluded_reason_counts"] == {"excluded_by_registry": 1, "invalid_or_excluded": 1}
    assert all(record["registry_valid_smiles"] for record in audit["records"])
    assert run_descriptor_workflow("synthetic", profile=_profile(), sampled=True)
    frame, _ = load_features_table("synthetic")
    assert frame["identifier"].tolist() == ["B", "001"]


def test_sample_without_validity_column_preserves_existing_contract(workflow_root):
    sample = _sample_with_excluded_rows()
    path = Path(get_path("registry", "synthetic", "molecules.csv"))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.drop(columns=["valid_smiles"]).to_csv(path, index=False)
    sample.write_text("id\nNA\n001\n", encoding="utf-8")
    inputs, audit = load_feature_inputs("synthetic", sampled=True)
    assert [item.identifier for item in inputs] == ["NA", "001"]
    assert audit["eligible_row_count"] == 4
    assert all(record["registry_valid_smiles"] is None for record in audit["records"])


def test_ineligible_sample_rejects_diagnostic_without_invalidating_current_matrix(current_matrix, monkeypatch):
    base, before = current_matrix
    marker_before = (base / ATTEMPT_STATUS_FILENAME).read_bytes()
    _sample_with_excluded_rows()
    def forbidden(*args, **kwargs):
        pytest.fail("ineligible diagnostic sample must not reach the engine")
    monkeypatch.setattr(DescriptorEngine, "calculate_batch", forbidden)
    assert not run_descriptor_workflow("synthetic", profile=_profile(), sampled=True, diagnostic=True)
    _assert_publication_bytes(before)
    assert (base / ATTEMPT_STATUS_FILENAME).read_bytes() == marker_before
    assert not (base / "diagnostic").exists()


def test_ineligible_strict_sample_marks_previous_matrix_stale_and_recovers(current_matrix, monkeypatch):
    base, before = current_matrix
    sample = _sample_with_excluded_rows()
    with monkeypatch.context() as patch:
        def forbidden(*args, **kwargs):
            pytest.fail("ineligible strict sample must not reach the engine")
        patch.setattr(DescriptorEngine, "calculate_batch", forbidden)
        assert not run_descriptor_workflow("synthetic", profile=_profile(), sampled=True)
    _assert_stale_matrix(base, before, "input_or_calculation_failed")
    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert "'NA' (excluded_by_registry)" in marker["error"]["message"]
    assert "'0003' (invalid_or_excluded)" in marker["error"]["message"]
    sample.write_text("id\n001\nB\n", encoding="utf-8")
    assert run_descriptor_workflow("synthetic", profile=_profile(), sampled=True)
    frame, _ = load_features_table("synthetic")
    assert frame["identifier"].tolist() == ["001", "B"]


def test_invalid_selected_input_retains_failed_evidence_without_normal_matrix(workflow_root):
    path = _write_registry(rows=[("good", "CCO"), ("bad", "C1CC")])
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[1, "canonical_smiles"] = ""
    # The registry admitted this row; a new engine parse must still detect failure.
    frame.loc[1, "mol_parse_status"] = "valid"
    frame.to_csv(path, index=False)
    sample = Path(get_path("tanimoto", "synthetic", "samples", "sampled_ids.csv"))
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("id\ngood\nbad\n", encoding="utf-8")

    assert run_descriptor_workflow(
        "synthetic", profile=_profile(), sampled=True
    ) is False

    base = Path(get_features_path("synthetic"))
    assert not (base / "features.csv").exists()
    attempts = list((base / "failed").glob("*/descriptor_results.json"))
    assert len(attempts) == 1
    document = json.loads(attempts[0].read_text(encoding="utf-8"))
    assert document["engine_result"]["summary"]["status_counts"]["invalid_molecule"] == 2
    assert document["output_table"]["null_cells"] == 2


def test_failed_rerun_marks_previous_complete_matrix_stale(workflow_root):
    _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    original = (base / "features.csv").read_bytes()

    path = Path(get_path("registry", "synthetic", "molecules.csv"))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[0, "canonical_smiles"] = "C1CC"
    frame.to_csv(path, index=False)
    assert run_descriptor_workflow("synthetic", profile=_profile()) is False
    assert (base / "features.csv").read_bytes() == original
    with pytest.raises(FeatureArtifactValidationError, match="latest strict"):
        load_features_table("synthetic")


def test_repeatability_order_fingerprints_and_stale_pickle_removal(workflow_root):
    _write_registry(rows=[("A", "CCO"), ("B", "c1ccccc1")])
    first = _profile(("MW", "RingCount"))
    second = _profile(("RingCount", "MW"))

    assert run_descriptor_workflow(
        "synthetic", profile=first, save_pickle=True
    )
    base = Path(get_features_path("synthetic"))
    first_results = json.loads((base / RESULTS_FILENAME).read_text(encoding="utf-8"))
    first_fingerprint = first_results["engine_result"]["profile"]["fingerprint"]
    assert (base / "features.pkl").exists()

    assert run_descriptor_workflow("synthetic", profile=second)
    second_results = json.loads((base / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert second_results["engine_result"]["profile"]["fingerprint"] != first_fingerprint
    assert list(pd.read_csv(base / "features.csv").columns) == [
        "SMILES", "identifier", "RingCount", "MW",
    ]
    assert not (base / "features.pkl").exists()

    before = {
        name: (base / name).read_bytes()
        for name in ("features.csv", RESULTS_FILENAME, "features_metadata.json")
    }
    assert run_descriptor_workflow("synthetic", profile=second)
    assert {
        name: (base / name).read_bytes()
        for name in before
    } == before


@pytest.mark.parametrize("target", ["features.csv", RESULTS_FILENAME, "features_metadata.json"])
def test_canonical_reader_rejects_tampered_contract(workflow_root, target):
    _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    path = Path(get_features_path("synthetic")) / target
    if target == "features.csv":
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    else:
        document = json.loads(path.read_text(encoding="utf-8"))
        if target == RESULTS_FILENAME:
            document["source_control"]["dirty"] = "tampered"
        else:
            document["profile"]["fingerprint"] = "tampered"
        path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(FeatureArtifactValidationError):
        load_features_table("synthetic")


def test_diagnostic_is_segregated_and_never_published_normally(workflow_root):
    _write_registry(rows=[("ethanol", "CCO"), ("invalid", "C1CC")])
    profile = "rdkit_2d_complete_registry"

    assert run_descriptor_workflow("synthetic", profile=profile, diagnostic=True)

    base = Path(get_features_path("synthetic"))
    assert not (base / "features.csv").exists()
    result_paths = list((base / "diagnostic").glob("*/descriptor_results.json"))
    assert len(result_paths) == 1
    document = json.loads(result_paths[0].read_text(encoding="utf-8"))
    assert document["consumer_ready"] is False
    assert document["execution_mode"] == "diagnostic"
    assert document["engine_result"]["summary"]["descriptor_count"] == 217
    assert document["engine_result"]["summary"]["cell_count"] == 434


def test_custom_profile_file_schema_aliases_and_partial_group_rationale(workflow_root, tmp_path):
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({
        "schema_version": "1.0",
        "identifier": "alias-selection",
        "version": "1",
        "profile_type": "custom",
        "status": "executable",
        "selection_rationale": "Explicit partial group used for a regression fixture.",
        "descriptors": ["Chi2n", "PEOE_VSA1"],
    }), encoding="utf-8")

    profile = load_profile_file(profile_path)
    assert [member.reference for member in profile.members] == ["Chi2n", "PEOE_VSA1"]
    _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile_file=profile_path)
    frame, _ = load_features_table("synthetic")
    assert list(frame.columns) == ["SMILES", "identifier", "Chi2", "PEOE_VSA1"]


def test_profile_file_rejects_unknown_schema_mixed_selection_and_bad_fields(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "schema_version": "9",
        "identifier": "x",
        "version": "1",
        "profile_type": "custom",
        "status": "executable",
        "descriptors": ["MW"],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_profile_file(bad)

    with pytest.raises(ValueError, match="mutually exclusive"):
        from hddflyzer.chem.descriptor_workflow import resolve_profile_selection
        resolve_profile_selection("rdkit_2d", profile_file=bad)


def test_manifest_failure_restores_previous_complete_outputs(workflow_root, monkeypatch):
    _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    protected = ("features.csv", RESULTS_FILENAME, "features_metadata.json")
    before = {name: (base / name).read_bytes() for name in protected}

    monkeypatch.setattr(
        "hddflyzer.chem.descriptor_workflow.update_manifest",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected manifest failure")),
    )
    assert run_descriptor_workflow(
        "synthetic", profile=_profile(("RingCount", "MW"))
    ) is False
    after = {name: (base / name).read_bytes() for name in protected}
    assert after == before
    status = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert status["latest_strict_attempt"] == "publication_failed"
    assert status["previous_normal_output_is_current"] is False
    with pytest.raises(FeatureArtifactValidationError, match="latest strict"):
        load_features_table("synthetic")


def _publication_fixture(prior, save_pickle, prior_pickle=False):
    """Build a small filesystem transaction without repeating engine tests."""
    base = Path(get_features_path("synthetic"))
    base.mkdir(parents=True)
    dataset = Path(get_dataset_path("synthetic"))
    staged = base / ".test-staging"
    staged.mkdir()
    names = {
        "csv": "features.csv", "results": RESULTS_FILENAME,
        "metadata": "features_metadata.json", "attempt_status": ATTEMPT_STATUS_FILENAME,
    }
    if save_pickle:
        names["pickle"] = "features.pkl"
    files = {key: staged / name for key, name in names.items()}
    for path in files.values():
        path.write_bytes(b"new " + path.name.encode())
    if prior:
        original_names = [name for name in names.values() if name != "features.pkl"]
        if prior_pickle:
            original_names.append("features.pkl")
        for name in original_names:
            (base / name).write_bytes(b"old " + name.encode())
        update_manifest("synthetic", "data.prepare", [])
    protected = [base / name for name in set(names.values()) | {"features.pkl"}]
    protected += [dataset / "manifest.json", dataset / "workflow_summary.md"]
    before = {p: p.read_bytes() if p.exists() else None for p in protected}
    return base, staged, files, before


def _assert_publication_bytes(before):
    assert {p: p.read_bytes() if p.exists() else None for p in before} == before


def _charge_profile():
    from hddflyzer.chem.descriptors.descriptor_diagnostics import PARTIAL_CHARGE_RULE

    return _profile(PARTIAL_CHARGE_RULE.descriptor_ids)


def _rewrite_strict_charge_gate_result(base, document):
    import hashlib

    result_path = base / RESULTS_FILENAME
    metadata_path = base / "features_metadata.json"
    result_path.write_text(json.dumps(document), encoding="utf-8")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["file_byte_sha256"][RESULTS_FILENAME] = hashlib.sha256(
        result_path.read_bytes()
    ).hexdigest()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")


def _synthetic_charge_batch(
    mode=ExecutionMode.STRICT, *, values=(1.0, 2.0, 3.0, 4.0), inputs=None
):
    from collections import Counter

    from hddflyzer.chem.descriptors import (
        AvailabilityStatus,
        DescriptorCatalog,
        DescriptorDefinition,
        Dimensionality,
        ImplementationStatus,
        ScientificStatus,
        SupportStatus,
    )
    from hddflyzer.chem.descriptors.descriptor_diagnostics import PARTIAL_CHARGE_RULE

    calls = Counter()
    definitions = []
    for identifier, value in zip(PARTIAL_CHARGE_RULE.descriptor_ids, values):
        def calculator(molecule, *, value=value, descriptor_id=identifier):
            calls[descriptor_id] += 1
            return value

        definitions.append(
            DescriptorDefinition(
                identifier=identifier,
                output_name=identifier,
                provider="rdkit",
                calculator=calculator,
                family="partial_charge",
                definition="Synthetic strict charge gate scalar",
                source="tests.test_descriptor_workflow",
                unit_or_convention="test",
                dimensionality=Dimensionality.ONE_D_TWO_D,
                provider_version="2026.03.2",
                requirements=("molecule_2d",),
                parameter_names=(),
                support_status=SupportStatus.SUPPORTED,
                availability=AvailabilityStatus.AVAILABLE,
                implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
                scientific_status=ScientificStatus.PROPOSED,
                implementation_reference=f"rdkit.Chem.Descriptors.descList:{identifier}",
            )
        )
    profile = _charge_profile()
    if inputs is None:
        inputs = (MoleculeInput("A", "CCO"),)
    batch = DescriptorEngine(DescriptorCatalog(tuple(definitions))).calculate_batch(
        inputs,
        profile,
        mode=mode,
    )
    return batch, calls


def _synthetic_strict_charge_gate_collector(kind):
    from hddflyzer.chem.descriptors.descriptor_diagnostics import (
        PARTIAL_CHARGE_RULE,
        CellEvidence,
        EvidenceStatus,
        ProbeObservation,
        ProbeObservationKind,
        ReplayValue,
        RuleEvaluation,
        SharedChargeProbe,
    )

    def collect(batch, inputs, execution_context_sha256, engine_batch_sha256):
        probe = SharedChargeProbe(
            probe_id="D06-CHG-01:probe:0",
            molecule_position=0,
            molecule_id="A",
            policy="synthetic strict charge gate probe",
            observations=tuple(
                ProbeObservation(position, atomic_number, ProbeObservationKind.FINITE, 0.1)
                for position, atomic_number in enumerate((6, 6, 8))
            ),
            replay_values=tuple(
                ReplayValue(
                    descriptor_id,
                    ProbeObservationKind.FINITE,
                    batch.molecules[0].descriptors[position].value,
                )
                for position, descriptor_id in enumerate(PARTIAL_CHARGE_RULE.descriptor_ids)
            ),
        )
        evidence = tuple(
            CellEvidence(
                molecule_id="A",
                molecule_position=0,
                descriptor_position=position,
                descriptor_result=cell,
                execution_context_sha256=execution_context_sha256,
                engine_batch_sha256=engine_batch_sha256,
                rule_evaluations=(
                    RuleEvaluation(
                        rule_id=PARTIAL_CHARGE_RULE.rule_id,
                        rule_revision=PARTIAL_CHARGE_RULE.revision,
                        evidence_status=(
                            EvidenceStatus.UNRESOLVED
                            if kind == "unresolved"
                            else EvidenceStatus.NOT_TRIGGERED
                        ),
                        reason="synthetic focused gate evidence",
                        shared_probe_id=(probe.probe_id if kind != "unresolved" else None),
                    ),
                ),
            )
            for position, cell in enumerate(batch.molecules[0].descriptors)
        )
        if kind == "missing":
            return evidence[:-1], (probe,)
        return evidence, ()

    return collect


@pytest.mark.skipif(
    rdBase.rdkitVersion != "2026.03.2",
    reason="Provider-specific evidence requires RDKit 2026.03.2",
)
def test_strict_charge_gate_passes_ethanol_and_blocks_compromised_finite_cells(
    workflow_root,
    monkeypatch,
):
    import hashlib

    import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics

    _write_registry(rows=[("ethanol", "CCO")])
    engine_calls = 0
    probe_calls = 0
    original_calculate = DescriptorEngine.calculate_batch
    original_probe = diagnostics._probe_partial_charges

    def counted_calculate(self, *args, **kwargs):
        nonlocal engine_calls
        engine_calls += 1
        return original_calculate(self, *args, **kwargs)

    def counted_probe(*args, **kwargs):
        nonlocal probe_calls
        probe_calls += 1
        return original_probe(*args, **kwargs)

    monkeypatch.setattr(DescriptorEngine, "calculate_batch", counted_calculate)
    monkeypatch.setattr(diagnostics, "_probe_partial_charges", counted_probe)

    assert run_descriptor_workflow("synthetic", profile=_charge_profile())
    base = Path(get_features_path("synthetic"))
    result_path = base / RESULTS_FILENAME
    metadata_path = base / "features_metadata.json"
    successful_result = json.loads(result_path.read_text(encoding="utf-8"))
    successful_result_bytes = result_path.read_bytes()
    successful_metadata_bytes = metadata_path.read_bytes()
    gate = successful_result["strict_charge_gate"]
    assert gate["decision"] == "passed"
    assert [
        item["rule_evaluations"][0]["evidence_status"]
        for item in gate["cell_evidence"]
    ] == ["not_triggered"] * 4
    assert len(gate["charge_probes"]) == 1
    assert load_features_table("synthetic")[0].shape == (1, 6)

    missing_gate = json.loads(json.dumps(successful_result))
    del missing_gate["strict_charge_gate"]
    _rewrite_strict_charge_gate_result(base, missing_gate)
    for allow_legacy in (False, True):
        with pytest.raises(FeatureArtifactValidationError, match="regenerate"):
            load_features_table("synthetic", allow_legacy=allow_legacy)
    assert engine_calls == 1

    altered_gate = json.loads(json.dumps(successful_result))
    altered_gate["strict_charge_gate"]["decision"] = "blocked"
    _rewrite_strict_charge_gate_result(base, altered_gate)
    with pytest.raises(FeatureArtifactValidationError, match="Strict charge gate"):
        load_features_table("synthetic")
    assert engine_calls == 1

    result_path.write_bytes(successful_result_bytes)
    metadata_path.write_bytes(successful_metadata_bytes)
    normal_paths = [
        base / "features.csv",
        result_path,
        metadata_path,
        Path(get_dataset_path("synthetic", "manifest.json")),
        Path(get_dataset_path("synthetic", "workflow_summary.md")),
    ]
    normal_before = {path: path.read_bytes() for path in normal_paths}

    _write_registry(rows=[("compromised", "C[Fe]C.CCO")])
    assert run_descriptor_workflow("synthetic", profile=_charge_profile()) is False
    assert engine_calls == 2
    assert probe_calls == 2
    assert {path: path.read_bytes() for path in normal_paths} == normal_before

    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert marker["latest_strict_attempt"] == "failed_diagnostic_gate"
    assert marker["consumer_ready"] is False
    failed_path = base / marker["evidence_path"] / RESULTS_FILENAME
    failed = json.loads(failed_path.read_text(encoding="utf-8"))
    assert failed["artifact_status"] == "failed_diagnostic_gate"
    assert failed["consumer_ready"] is False
    assert failed["strict_charge_gate"]["decision"] == "blocked"
    assert [
        cell["status"]
        for cell in failed["engine_result"]["molecules"][0]["descriptors"]
    ] == ["calculated"] * 4
    assert all(
        isinstance(cell["value"], (int, float))
        for cell in failed["engine_result"]["molecules"][0]["descriptors"]
    )
    assert [
        item["rule_evaluations"][0]["evidence_status"]
        for item in failed["strict_charge_gate"]["cell_evidence"]
    ] == ["confirmed"] * 4
    assert hashlib.sha256(failed_path.read_bytes()).hexdigest()
    with pytest.raises(FeatureArtifactValidationError, match="latest strict"):
        load_features_table("synthetic")


def test_strict_charge_gate_unavailable_accreditation_blocks_without_probe(
    workflow_root,
    monkeypatch,
):
    import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics

    _write_registry(rows=[("ethanol", "CCO")])
    engine_calls = 0
    original_calculate = DescriptorEngine.calculate_batch

    def counted_calculate(self, *args, **kwargs):
        nonlocal engine_calls
        engine_calls += 1
        return original_calculate(self, *args, **kwargs)

    monkeypatch.setattr(DescriptorEngine, "calculate_batch", counted_calculate)
    monkeypatch.setattr(
        diagnostics,
        "_verify_partial_charge_provider",
        lambda: (None, "synthetic unavailable accreditation"),
    )
    monkeypatch.setattr(
        diagnostics,
        "_probe_partial_charges",
        lambda *args, **kwargs: pytest.fail("unavailable accreditation ran a probe"),
    )

    assert run_descriptor_workflow("synthetic", profile=_charge_profile()) is False
    assert engine_calls == 1
    base = Path(get_features_path("synthetic"))
    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    failed = json.loads(
        (base / marker["evidence_path"] / RESULTS_FILENAME).read_text(encoding="utf-8")
    )
    gate = failed["strict_charge_gate"]
    assert gate["decision"] == "blocked"
    assert gate["charge_probes"] == []
    assert [
        item["rule_evaluations"][0]["evidence_status"]
        for item in gate["cell_evidence"]
    ] == ["not_evaluated"] * 4
    assert not (base / "features.csv").exists()


@pytest.mark.parametrize("evidence_kind", ["missing", "unresolved"])
def test_strict_charge_gate_synthetic_incomplete_or_unresolved_evidence_blocks(
    workflow_root,
    monkeypatch,
    evidence_kind,
):
    import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics

    _write_registry(rows=[("A", "CCO")])
    batch, scalar_calls = _synthetic_charge_batch()
    engine_calls = 0

    def synthetic_engine(*args, **kwargs):
        nonlocal engine_calls
        engine_calls += 1
        return batch

    monkeypatch.setattr(DescriptorEngine, "calculate_batch", synthetic_engine)
    monkeypatch.setattr(
        diagnostics,
        "_collect_partial_charge_diagnostics",
        _synthetic_strict_charge_gate_collector(evidence_kind),
    )

    assert run_descriptor_workflow("synthetic", profile=_charge_profile()) is False
    assert engine_calls == 1
    assert sum(scalar_calls.values()) == 4
    base = Path(get_features_path("synthetic"))
    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    failed = json.loads(
        (base / marker["evidence_path"] / RESULTS_FILENAME).read_text(encoding="utf-8")
    )
    gate = failed["strict_charge_gate"]
    assert gate["decision"] == "blocked"
    if evidence_kind == "missing":
        assert len(gate["cell_evidence"]) == 3
        assert len(gate["charge_probes"]) == 1
    else:
        assert [
            item["rule_evaluations"][0]["evidence_status"]
            for item in gate["cell_evidence"]
        ] == ["unresolved"] * 4
        assert gate["charge_probes"] == []


def test_strict_charge_gate_skips_no_charge_and_diagnostic_paths(
    workflow_root,
    monkeypatch,
):
    import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics

    _write_registry(rows=[("A", "CCO")])
    monkeypatch.setattr(
        diagnostics,
        "_collect_partial_charge_diagnostics",
        lambda *args, **kwargs: pytest.fail("ineligible workflow ran the charge gate"),
    )
    assert run_descriptor_workflow("synthetic", profile=_profile(("MW",)))
    base = Path(get_features_path("synthetic"))
    normal = json.loads((base / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert "strict_charge_gate" not in normal
    assert load_features_table("synthetic")[0].shape == (1, 3)

    diagnostic_batch, scalar_calls = _synthetic_charge_batch(
        mode=ExecutionMode.DIAGNOSTIC
    )
    engine_calls = 0

    def synthetic_diagnostic(*args, **kwargs):
        nonlocal engine_calls
        engine_calls += 1
        return diagnostic_batch

    monkeypatch.setattr(DescriptorEngine, "calculate_batch", synthetic_diagnostic)
    assert run_descriptor_workflow(
        "synthetic",
        profile=_charge_profile(),
        diagnostic=True,
    )
    assert engine_calls == 1
    assert sum(scalar_calls.values()) == 4
    attempts = list((base / "diagnostic").glob("*/descriptor_results.json"))
    assert len(attempts) == 1
    diagnostic = json.loads(attempts[0].read_text(encoding="utf-8"))
    assert diagnostic["execution_mode"] == "diagnostic"
    assert "strict_charge_gate" not in diagnostic


def _coherent_strict_charge_evidence(batch, inputs, context_hash, batch_hash):
    from hddflyzer.chem.descriptors.descriptor_diagnostics import (
        CellEvidence,
        EvidenceStatus,
        ProbeObservation,
        ProbeObservationKind,
        ReplayValue,
        RuleEvaluation,
        SharedChargeProbe,
    )

    evidence, probes = [], []
    for position, molecule in enumerate(batch.molecules):
        probe_id = f"D06-CHG-01:probe:{position}"
        probes.append(SharedChargeProbe(
            probe_id=probe_id, molecule_id=molecule.identifier,
            molecule_position=position, policy="synthetic coherent charge probe",
            observations=tuple(
                ProbeObservation(i, atomic_number, ProbeObservationKind.FINITE, charge)
                for i, (atomic_number, charge) in enumerate(((6, -0.2), (6, 0.1), (8, 0.4)))
            ),
            replay_values=tuple(
                ReplayValue(cell.descriptor_id, ProbeObservationKind.FINITE, cell.value)
                for cell in molecule.descriptors
            ),
        ))
        for descriptor_position, cell in enumerate(molecule.descriptors):
            evidence.append(CellEvidence(
                molecule_id=molecule.identifier, molecule_position=position,
                descriptor_position=descriptor_position, descriptor_result=cell,
                execution_context_sha256=context_hash, engine_batch_sha256=batch_hash,
                rule_evaluations=(RuleEvaluation(
                    rule_id="D06-CHG-01", rule_revision="1",
                    evidence_status=EvidenceStatus.NOT_TRIGGERED,
                    reason="synthetic coherent charge evidence", shared_probe_id=probe_id,
                ),),
            ))
    return tuple(evidence), tuple(probes)


@pytest.mark.parametrize("route", ["publication", "reader"])
def test_strict_charge_gate_rejects_contradictory_atomic_observations(
    workflow_root, monkeypatch, route,
):
    from dataclasses import replace

    import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics

    _write_registry(rows=[("A", "CCO"), ("B", "CCO")])
    inputs = (MoleculeInput("A", "CCO"), MoleculeInput("B", "CCO"))
    batch, calls = _synthetic_charge_batch(values=(-0.2, 0.4, 0.2, 0.4), inputs=inputs)
    monkeypatch.setattr(DescriptorEngine, "calculate_batch", lambda *a, **k: batch)
    monkeypatch.setattr(
        diagnostics, "_collect_partial_charge_diagnostics", _coherent_strict_charge_evidence,
    )
    assert run_descriptor_workflow("synthetic", profile=_charge_profile())
    base = Path(get_features_path("synthetic"))
    assert load_features_table("synthetic")[0].shape == (2, 6)
    original = {
        name: (base / name).read_bytes()
        for name in (RESULTS_FILENAME, "features_metadata.json", "features.csv")
    }

    # All scalar/replay values remain equal, but atom extrema change.
    if route == "reader":
        document = json.loads(original[RESULTS_FILENAME])
        document["strict_charge_gate"]["charge_probes"][1]["observations"][0]["value"] = 0.9
        _rewrite_strict_charge_gate_result(base, document)
        with pytest.raises(FeatureArtifactValidationError, match="replay"):
            load_features_table("synthetic")
    else:
        def contradictory(*args):
            evidence, probes = _coherent_strict_charge_evidence(*args)
            probe = probes[1]
            altered = replace(probe.observations[0], value=0.9)
            return evidence, (probes[0], replace(probe, observations=(altered, *probe.observations[1:])))

        monkeypatch.setattr(diagnostics, "_collect_partial_charge_diagnostics", contradictory)
        assert run_descriptor_workflow("synthetic", profile=_charge_profile()) is False
        marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
        assert marker["latest_strict_attempt"] == "failed_diagnostic_gate"
        assert {name: (base / name).read_bytes() for name in original} == original
    assert sum(calls.values()) == 8


@pytest.mark.parametrize("route", ["publication", "reader"])
def test_strict_charge_gate_validates_probes_and_evidence_once_per_molecule(monkeypatch, route):
    import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics
    from hddflyzer.io.readers import _validate_strict_charge_gate

    inputs = tuple(MoleculeInput(str(i), "CCO") for i in range(12))
    batch, calls = _synthetic_charge_batch(values=(-0.2, 0.4, 0.2, 0.4), inputs=inputs)
    context_hash, batch_hash = batch.context.canonical_sha256, batch.canonical_sha256
    evidence, probes = _coherent_strict_charge_evidence(batch, inputs, context_hash, batch_hash)
    replay_calls = []
    original_replay = diagnostics._replay_values

    def counted_replay(charges):
        replay_calls.append(charges)
        return original_replay(charges)

    monkeypatch.setattr(diagnostics, "_replay_values", counted_replay)

    class CountedTuple(tuple):
        visits = 0
        def __iter__(self):
            for item in super().__iter__():
                self.visits += 1
                yield item

    class CountedList(list):
        visits = 0
        def __iter__(self):
            for item in super().__iter__():
                self.visits += 1
                yield item

    if route == "publication":
        counted = CountedTuple(evidence)
        assert workflow._strict_charge_gate_passes(
            batch, counted, probes, diagnostics.PARTIAL_CHARGE_RULE.descriptor_ids,
            context_hash, batch_hash,
        )
    else:
        counted = CountedList(item.to_dict() for item in evidence)
        gate = {
            "schema_version": "1.0", "rule_id": "D06-CHG-01", "rule_revision": "1",
            "decision": "passed", "engine_batch_sha256": batch_hash,
            "execution_context_sha256": context_hash, "cell_evidence": counted,
            "charge_probes": [probe.to_dict() for probe in probes],
        }
        _validate_strict_charge_gate(batch.to_dict(), {
            "engine_result_canonical_sha256": batch_hash, "strict_charge_gate": gate,
        })
    assert counted.visits == len(evidence)
    assert len(replay_calls) == len(inputs)
    assert sum(calls.values()) == 4 * len(inputs)


def _recovery_dirs(workflow_root):
    return list(workflow_root.glob(".hddflyzer-descriptor-backup-*"))


@pytest.mark.parametrize("name", [
    "features.csv", RESULTS_FILENAME, "features_metadata.json",
    ATTEMPT_STATUS_FILENAME, "features.pkl", "manifest.json", "workflow_summary.md",
])
def test_publication_backup_failure_preserves_all_originals(workflow_root, monkeypatch, name):
    base, staged, files, before = _publication_fixture(True, False, True)
    original_copy, original_replace = workflow.shutil.copy2, workflow.os.replace

    def fail_backup(operation):
        def call(source, destination, *args, **kwargs):
            if Path(source).name == name and Path(destination).parent.name.startswith(
                ".hddflyzer-descriptor-backup-"
            ):
                # A partial backup is not a complete backup.
                Path(destination).write_bytes(b"partial")
                raise OSError("injected backup failure")
            return operation(source, destination, *args, **kwargs)
        return call

    monkeypatch.setattr(workflow.shutil, "copy2", fail_backup(original_copy))
    monkeypatch.setattr(workflow.os, "replace", fail_backup(original_replace))
    with pytest.raises(workflow.ArtifactPublicationError, match="injected backup failure"):
        workflow._publish_normal("synthetic", base, staged, files, {}, save_pickle=False)
    _assert_publication_bytes(before)
    assert not staged.exists()
    assert not _recovery_dirs(workflow_root)


@pytest.mark.parametrize("prior,prior_pickle,save_pickle,key", [
    (prior, prior_pickle, save_pickle, key)
    for prior, prior_pickle, save_pickle in (
        (False, False, True), (True, False, True), (True, True, True), (True, True, False),
    )
    for key in ("csv", "results", "metadata", "attempt_status", "pickle", "manifest")
    if save_pickle or key != "pickle"
])
def test_publication_failure_restores_original_bytes(
    workflow_root, monkeypatch, prior, prior_pickle, save_pickle, key,
):
    base, staged, files, before = _publication_fixture(prior, save_pickle, prior_pickle)
    original_replace = workflow.os.replace
    original_manifest = workflow.update_manifest

    def replace(source, destination):
        original_replace(source, destination)
        if key != "manifest" and Path(source) == files[key]:
            # Failure after mutation, not just before it.
            raise OSError("injected promotion failure")

    def manifest(*args, **kwargs):
        original_manifest(*args, **kwargs)
        raise OSError("injected manifest failure")

    monkeypatch.setattr(workflow.os, "replace", replace)
    if key == "manifest":
        monkeypatch.setattr(workflow, "update_manifest", manifest)
    with pytest.raises(workflow.ArtifactPublicationError, match="prior outputs were restored"):
        workflow._publish_normal("synthetic", base, staged, files, {}, save_pickle=save_pickle)
    _assert_publication_bytes(before)
    assert not staged.exists()
    assert not _recovery_dirs(workflow_root)


@pytest.mark.parametrize("phase", ["backup", "promotion", "metadata", "manifest", "stale_pickle"])
def test_publication_interrupt_preserves_originals(workflow_root, monkeypatch, phase):
    base, staged, files, before = _publication_fixture(True, False, True)
    original_copy = workflow.shutil.copy2
    original_replace = workflow.os.replace
    original_json = workflow._strict_json
    original_manifest = workflow.update_manifest
    original_unlink = Path.unlink

    def copy(source, destination, *args, **kwargs):
        result = original_copy(source, destination, *args, **kwargs)
        if phase == "backup" and Path(source).name == RESULTS_FILENAME:
            raise KeyboardInterrupt("injected interruption")
        return result

    def replace(source, destination):
        original_replace(source, destination)
        if phase == "promotion" and Path(source) == files["results"]:
            raise KeyboardInterrupt("injected interruption")

    def write_json(path, document):
        original_json(path, document)
        if phase == "metadata":
            raise KeyboardInterrupt("injected interruption")

    def manifest(*args, **kwargs):
        original_manifest(*args, **kwargs)
        if phase == "manifest":
            raise KeyboardInterrupt("injected interruption")

    def unlink(path, *args, **kwargs):
        original_unlink(path, *args, **kwargs)
        if phase == "stale_pickle" and path == base / "features.pkl":
            raise KeyboardInterrupt("injected interruption")

    monkeypatch.setattr(workflow.shutil, "copy2", copy)
    monkeypatch.setattr(workflow.os, "replace", replace)
    monkeypatch.setattr(workflow, "_strict_json", write_json)
    monkeypatch.setattr(workflow, "update_manifest", manifest)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(KeyboardInterrupt, match="injected interruption"):
        workflow._publish_normal("synthetic", base, staged, files, {}, save_pickle=False)
    _assert_publication_bytes(before)
    assert not staged.exists()
    assert not _recovery_dirs(workflow_root)


@pytest.mark.parametrize("interrupted", [False, True])
def test_failed_restoration_retains_backup_and_reports_location(
    workflow_root, monkeypatch, interrupted,
):
    base, staged, files, before = _publication_fixture(True, True, True)
    original_replace = workflow.os.replace
    target = base / RESULTS_FILENAME

    def replace(source, destination):
        if Path(source).parent.name.startswith(".hddflyzer-descriptor-backup-") and Path(destination) == target:
            raise OSError("injected restoration failure")
        original_replace(source, destination)
        if Path(source) == files["results"]:
            if interrupted:
                raise KeyboardInterrupt("injected promotion interruption")
            raise OSError("injected promotion failure")

    monkeypatch.setattr(workflow.os, "replace", replace)
    error_type = KeyboardInterrupt if interrupted else workflow.ArtifactPublicationError
    with pytest.raises(error_type) as error:
        workflow._publish_normal("synthetic", base, staged, files, {}, save_pickle=True)
    recovery, = _recovery_dirs(workflow_root)
    backup, = recovery.glob(f"*-{RESULTS_FILENAME}")
    assert backup.read_bytes() == before[target]
    message = str(error.value) + " ".join(getattr(error.value, "__notes__", ()))
    assert "rollback incomplete" in message
    assert str(recovery) in message
    assert str(target) in message
    _assert_publication_bytes({p: data for p, data in before.items() if p != target})
    assert not staged.exists()

def test_staging_write_failure_preserves_matrix_but_marks_it_stale(
    workflow_root, monkeypatch,
):
    _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    before = (base / "features.csv").read_bytes()

    monkeypatch.setattr(
        "hddflyzer.chem.descriptor_workflow._write_staged_artifacts",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected write failure")),
    )
    assert run_descriptor_workflow("synthetic", profile=_profile()) is False
    assert (base / "features.csv").read_bytes() == before
    with pytest.raises(FeatureArtifactValidationError, match="latest strict"):
        load_features_table("synthetic")


def test_actual_cli_requires_selection_and_runs_custom_profile_file(
    workflow_root, tmp_path, monkeypatch,
):
    _write_registry(rows=[("A", "CCO"), ("B", "c1ccccc1")])
    profile_path = tmp_path / "cli-profile.json"
    profile_path.write_text(json.dumps({
        "schema_version": "1.0",
        "identifier": "cli-fixture",
        "version": "1",
        "profile_type": "custom",
        "status": "executable",
        "descriptors": ["MW", "RingCount"],
    }), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", [
        "hddflyzer", "chem", "features", "synthetic",
        "--profile-file", str(profile_path),
    ])
    cli.main()
    frame, _ = load_features_table("synthetic")
    assert list(frame.columns) == ["SMILES", "identifier", "MW", "RingCount"]


def test_actual_cli_bare_feature_request_exits_nonzero(workflow_root, monkeypatch):
    _write_registry(rows=[("A", "CCO")])
    monkeypatch.setattr(sys, "argv", [
        "hddflyzer", "chem", "features", "synthetic",
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


@pytest.mark.parametrize("options", [
    ["--unknown"],
    ["--profile"],
    ["--profile", "rdkit_2d", "--profile-file", "profile.json"],
])
def test_actual_cli_rejects_invalid_intrinsic_options(
    workflow_root, monkeypatch, options,
):
    monkeypatch.setattr(sys, "argv", [
        "hddflyzer", "chem", "features", "synthetic", *options,
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_cli_read_only_profile_inspection_does_not_calculate(monkeypatch, capsys):
    monkeypatch.setattr(
        DescriptorEngine,
        "calculate_batch",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("inspection must not calculate")
        ),
    )
    cli._chem(["descriptors", "profiles"])
    document = json.loads(capsys.readouterr().out)
    assert document["compatibility_labels"] == [
        "rdkit_2d", "physicochemical", "topological", "3d", "hddf", "custom",
    ]


@pytest.fixture
def current_matrix(workflow_root):
    _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    base = Path(get_features_path("synthetic"))
    paths = [base / name for name in (
        "features.csv", RESULTS_FILENAME, "features_metadata.json", "features.pkl",
    )]
    paths += [Path(get_dataset_path("synthetic", name)) for name in (
        "manifest.json", "workflow_summary.md",
    )]
    return base, {path: path.read_bytes() for path in paths}


def _assert_stale_matrix(base, before, expected_status):
    _assert_publication_bytes(before)
    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert marker["latest_strict_attempt"] == expected_status
    assert marker["consumer_ready"] is False
    assert marker["previous_normal_output_is_current"] is False
    with pytest.raises(FeatureArtifactValidationError, match="latest strict"):
        load_features_table("synthetic")


@pytest.mark.parametrize("problem", ["duplicate", "blank", "missing_sample", "empty"])
def test_input_failure_invalidates_prior_matrix(current_matrix, problem):
    base, before = current_matrix
    if problem == "duplicate":
        _write_registry(rows=[("B", "CCO"), ("B", "CCN")])
    elif problem == "blank":
        _write_registry(rows=[("", "CCO")])
    elif problem == "empty":
        path = Path(get_path("registry", "synthetic", "molecules.csv"))
        frame = pd.read_csv(path)
        frame["valid_smiles"] = False
        frame.to_csv(path, index=False)
    assert run_descriptor_workflow(
        "synthetic", profile=_profile(), sampled=problem == "missing_sample",
    ) is False
    _assert_stale_matrix(base, before, "input_or_calculation_failed")
    # A new, valid strict publication must restore eligibility.
    _write_registry(rows=[("B", "CCN")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    frame, _ = load_features_table("synthetic")
    assert frame["identifier"].tolist() == ["B"]


@pytest.mark.parametrize("phase,error_type", [
    ("load_feature_inputs", KeyboardInterrupt),
    ("calculate_batch", ValueError),
    ("calculate_batch", RuntimeError),
    ("calculate_batch", KeyboardInterrupt),
    ("_write_staged_artifacts", KeyboardInterrupt),
    ("update_manifest", KeyboardInterrupt),
])
def test_attempt_failure_or_interruption_is_noncurrent(
    current_matrix, monkeypatch, phase, error_type,
):
    base, before = current_matrix

    def fail(*args, **kwargs):
        raise error_type("injected attempt failure")

    owner = DescriptorEngine if phase == "calculate_batch" else workflow
    monkeypatch.setattr(owner, phase, fail)
    if error_type is ValueError:
        assert run_descriptor_workflow("synthetic", profile=_profile()) is False
        expected_status = "input_or_calculation_failed"
    else:
        with pytest.raises(error_type, match="injected attempt failure"):
            run_descriptor_workflow("synthetic", profile=_profile())
        expected_status = "in_progress"
    _assert_stale_matrix(base, before, expected_status)


def test_failed_marker_update_leaves_noncurrent_barrier(current_matrix, monkeypatch):
    base, before = current_matrix
    write_json = workflow._strict_json

    def fail_terminal_marker(path, document):
        if document.get("latest_strict_attempt") == "input_or_calculation_failed":
            raise OSError("injected terminal marker write failure")
        return write_json(path, document)

    monkeypatch.setattr(workflow, "_strict_json", fail_terminal_marker)
    _write_registry(rows=[("B", "CCO"), ("B", "CCN")])
    assert run_descriptor_workflow("synthetic", profile=_profile()) is False
    _assert_stale_matrix(base, before, "in_progress")
    assert not list(base.glob(".descriptor-status-*"))


def test_initial_marker_failure_aborts_before_input_access(current_matrix, monkeypatch):
    base, before = current_matrix
    marker = base / ATTEMPT_STATUS_FILENAME
    marker_before = marker.read_bytes()
    write_json = workflow._strict_json

    def fail_initial_marker(path, document):
        if document.get("latest_strict_attempt") == "in_progress":
            Path(path).write_text("partial", encoding="utf-8")
            raise OSError("injected initial marker failure")
        return write_json(path, document)

    def forbidden(*args, **kwargs):
        pytest.fail("input access must not occur before the attempt barrier")

    monkeypatch.setattr(workflow, "_strict_json", fail_initial_marker)
    monkeypatch.setattr(workflow, "load_feature_inputs", forbidden)
    assert run_descriptor_workflow("synthetic", profile=_profile()) is False
    _assert_publication_bytes(before)
    assert marker.read_bytes() == marker_before
    assert not list(base.glob(".descriptor-status-*"))
    load_features_table("synthetic")


def test_preflight_rejection_and_diagnostic_leave_current_marker(current_matrix):
    base, before = current_matrix
    marker = base / ATTEMPT_STATUS_FILENAME
    marker_before = marker.read_bytes()
    assert run_descriptor_workflow("synthetic") is False
    assert run_descriptor_workflow("synthetic", profile="rdkit_2d") is False
    assert run_descriptor_workflow("synthetic", profile=_profile(), diagnostic=True)
    _assert_publication_bytes(before)
    assert marker.read_bytes() == marker_before
    load_features_table("synthetic")


def test_normal_matrix_stays_noncurrent_until_manifest_finishes(
    current_matrix, monkeypatch,
):
    _base, _ = current_matrix
    real_update_manifest = workflow.update_manifest
    seen = []

    def check_before_and_after_manifest(*args, **kwargs):
        for phase in ("before", "after"):
            with pytest.raises(FeatureArtifactValidationError, match="latest strict"):
                load_features_table("synthetic")
            seen.append(phase)
            if phase == "before":
                real_update_manifest(*args, **kwargs)

    monkeypatch.setattr(workflow, "update_manifest", check_before_and_after_manifest)
    assert run_descriptor_workflow("synthetic", profile=_profile(("RingCount",)))
    assert seen == ["before", "after"]
    frame, _ = load_features_table("synthetic")
    assert list(frame.columns) == ["SMILES", "identifier", "RingCount"]
    manifest = json.loads(Path(get_dataset_path("synthetic", "manifest.json")).read_text())
    assert not any(".descriptor-attempt-" in name for name in manifest["current_outputs"])


@pytest.mark.parametrize("attempt", ["diagnostic_complete", "diagnostic_partial", "failed"])
def test_segregated_attempts_stay_outside_manifest_and_descriptor_spaces(
    workflow_root, attempt
):
    from hddflyzer.results import (
        KIND_DESCRIPTOR_TABLE,
        KIND_UNKNOWN,
        ResultArtifact,
        classify_artifact,
        load_artifact,
        load_workflow_run,
    )

    registry = _write_registry(rows=[("A", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    if attempt != "diagnostic_complete":
        registry = _write_registry(rows=[("A", "CCO"), ("B", "C1CC")])
    diagnostic = attempt != "failed"
    assert run_descriptor_workflow(
        "synthetic", profile=_profile(), diagnostic=diagnostic, save_pickle=True
    ) is diagnostic
    category = "diagnostic" if diagnostic else "failed"
    evidence = next((base / category).iterdir())
    root = Path(get_dataset_path("synthetic"))
    original = {p: p.read_bytes() for p in evidence.iterdir() if p.is_file()}
    metadata = json.loads((evidence / "features_metadata.json").read_text())
    assert metadata["consumer_ready"] is False
    assert metadata["artifact_status"] == (
        attempt if diagnostic else "failed_incomplete"
    )

    # The original defect appeared after a legitimate later manifest update.
    manifest_path = Path(update_manifest("synthetic", "data.prepare", [str(registry)]))
    document = json.loads(manifest_path.read_text())
    paths = [p.relative_to(root).as_posix() for p in original]
    normalized = [p.replace("\\", "/") for p in document["current_outputs"]]
    assert not set(paths).intersection(normalized)
    assert "features/full/features.csv" in normalized
    assert not any(p in (root / "workflow_summary.md").read_text() for p in paths)
    assert {p: p.read_bytes() for p in original} == original

    # An older manifest may already have registered every evidence file.
    document["current_outputs"].extend(paths)
    document["output_categories"]["chem"].extend(paths)
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    run = load_workflow_run("synthetic", results_dir=workflow_root)
    assert not set(paths).intersection(p.replace("\\", "/") for p in run.current_outputs)
    assert not set(paths).intersection(run.outputs("chem"))
    assert not set(paths).intersection(a.relative_path for a in run.artifacts())
    assert [a.relative_path for a in run.artifacts(kind=KIND_DESCRIPTOR_TABLE)] == [
        "features/full/features.csv"
    ]
    for path in paths:
        assert classify_artifact(path) == KIND_UNKNOWN
        assert classify_artifact(path.replace("/", "\\")) == KIND_UNKNOWN
    with pytest.raises(FileNotFoundError):
        run.load_artifact(kind=KIND_DESCRIPTOR_TABLE, required=f"/{category}/")
    with pytest.raises(FileNotFoundError):
        run.descriptor_space(required=f"/{category}/")
    # The ordinary matrix remains usable for diagnostics, stale after strict failure.
    if diagnostic:
        assert run.descriptor_space().molecule_ids == ("A",)
    else:
        with pytest.raises(ValueError, match="stale"):
            run.descriptor_space()

    # Direct loading must not trust the kind or the supplied relative path alone.
    for filename in ("features.csv", "features.pkl"):
        path = evidence / filename
        artifact = ResultArtifact(path, "features/curated/fake.csv", "chem", KIND_DESCRIPTOR_TABLE)
        with pytest.raises(ValueError, match="Segregated descriptor evidence"):
            load_artifact(artifact, allow_pickle=True)
    # Explicit registration cannot reintroduce a normal operation for evidence.
    previous = manifest_path.read_bytes()
    with pytest.raises(ValueError, match="not a normal manifest output"):
        update_manifest("synthetic", "chem.features", [str(evidence / "features.csv")])
    assert manifest_path.read_bytes() == previous
    assert {p: p.read_bytes() for p in original} == original


def test_manifest_excludes_descriptor_temporary_files_only(workflow_root):
    from hddflyzer.results import KIND_UNKNOWN, classify_artifact

    registry = _write_registry(rows=[("A", "CCO")])
    root = Path(get_dataset_path("synthetic"))
    excluded = [
        "features/full/.descriptor-attempt-abcd/features.csv",
        "features/full/.descriptor-status-abcd",
        ".hddflyzer-descriptor-backup-abcd/001-features.csv",
    ]
    ordinary = [
        "features/reference/features_reference.csv",
        "features/curated/features_ml.csv",
        "features/full/diagnostic_notes.csv",
    ]
    for relative in excluded + ordinary:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("identifier,MW\nA,46.069\n", encoding="utf-8")
    manifest = json.loads(Path(update_manifest(
        "synthetic", "data.prepare", [str(registry)]
    )).read_text())
    current = {p.replace("\\", "/") for p in manifest["current_outputs"]}
    assert not current.intersection(excluded)
    assert set(ordinary) <= current
    assert all(classify_artifact(p) == KIND_UNKNOWN for p in excluded)
    assert all((root / p).exists() for p in excluded)


@pytest.mark.parametrize("category", ["diagnostic", "failed"])
def test_legacy_manifest_only_evidence_cannot_construct_descriptor_space(
    workflow_root, category
):
    from hddflyzer.results import (
        KIND_DESCRIPTOR_TABLE,
        KIND_UNKNOWN,
        ResultArtifact,
        classify_artifact,
        load_artifact,
        load_workflow_run,
    )

    root = Path(get_dataset_path("synthetic"))
    path = root / "features" / "full" / category / "old-attempt" / "features.csv"
    path.parent.mkdir(parents=True)
    path.write_text("identifier,MW\nA,46.069\n", encoding="utf-8")
    relative = path.relative_to(root).as_posix()
    (root / "manifest.json").write_text(json.dumps({
        "tag": "synthetic",
        "operations": [],
        "current_outputs": [relative.replace("/", "\\")],
        "output_categories": {"chem": [relative]},
        "workflow_contract": {},
    }), encoding="utf-8")
    run = load_workflow_run("synthetic", results_dir=workflow_root)
    assert run.artifacts(kind=KIND_DESCRIPTOR_TABLE) == []
    with pytest.raises(FileNotFoundError):
        run.descriptor_space()
    assert classify_artifact(relative) == KIND_UNKNOWN
    artifact = ResultArtifact(path, relative, "chem", KIND_DESCRIPTOR_TABLE)
    with pytest.raises(ValueError, match="Segregated descriptor evidence"):
        load_artifact(artifact)


@pytest.mark.parametrize("filename", ["features.csv", "features.pkl"])
def test_direct_artifact_loader_rejects_evidence_before_reading(
    workflow_root, monkeypatch, filename
):
    from hddflyzer.results import KIND_DESCRIPTOR_TABLE, ResultArtifact, load_artifact
    from hddflyzer.results import artifacts as artifact_module

    path = Path(get_features_path("synthetic")) / "diagnostic" / "attempt" / filename
    path.parent.mkdir(parents=True)
    path.write_bytes(b"must not be deserialized")

    def unexpected_read(*args, **kwargs):
        pytest.fail("Evidence reached the ordinary table reader")

    monkeypatch.setattr(artifact_module, "_load_table", unexpected_read)
    artifact = ResultArtifact(path, "features/curated/alias.csv", "chem", KIND_DESCRIPTOR_TABLE)
    with pytest.raises(ValueError, match="Segregated descriptor evidence"):
        load_artifact(artifact, allow_pickle=True)


@pytest.mark.parametrize("reader_name", [
    "load_features", "resolve_features_csv", "resolve_features_csv_latest",
])
def test_explicit_results_root_uses_same_contract(workflow_root, reader_name, monkeypatch):
    from hddflyzer.io import readers

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    monkeypatch.setattr(settings, "RESULTS_DIR", str(workflow_root / "other-root"))
    reader = getattr(readers, reader_name)
    result = reader("synthetic", base_dir=str(workflow_root))
    if reader_name == "load_features":
        assert result["identifier"].tolist() == ["001", "NA", "charged", "salt", "stereo"]
    else:
        assert Path(result) == base / "features.csv"
    status = base / ATTEMPT_STATUS_FILENAME
    status.write_text(json.dumps({"latest_strict_attempt": "failed"}), encoding="utf-8")
    for allow_legacy in (False, True):
        with pytest.raises(FeatureArtifactValidationError, match="stale"):
            reader("synthetic", base_dir=str(workflow_root), allow_legacy=allow_legacy)


@pytest.mark.parametrize("reader_name", [
    "load_features", "resolve_features_csv", "resolve_features_csv_latest",
])
def test_explicit_results_root_legacy_requires_opt_in(workflow_root, reader_name):
    from hddflyzer.io import readers

    base = Path(get_features_path("synthetic"))
    base.mkdir(parents=True)
    path = base / "features_legacy.csv"
    path.write_text("identifier,MW\nA,46.069\n", encoding="utf-8")
    reader = getattr(readers, reader_name)
    with pytest.raises(FeatureArtifactValidationError):
        reader("synthetic", base_dir=str(workflow_root))
    result = reader("synthetic", base_dir=str(workflow_root), allow_legacy=True)
    if reader_name == "load_features":
        assert result["identifier"].tolist() == ["A"]
    else:
        assert Path(result) == path


@pytest.mark.parametrize("filename", ["features.csv", "features.pkl"])
def test_semantic_intrinsic_loader_checks_freshness_before_read(workflow_root, monkeypatch, filename):
    from hddflyzer.results import KIND_DESCRIPTOR_TABLE, ResultArtifact, load_artifact

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    base = Path(get_features_path("synthetic"))
    artifact = ResultArtifact(base / filename, f"features/full/{filename}", "chem", KIND_DESCRIPTOR_TABLE)
    loaded = load_artifact(artifact, allow_pickle=True)
    assert loaded.data["identifier"].tolist() == ["001", "NA", "charged", "salt", "stereo"]
    (base / ATTEMPT_STATUS_FILENAME).write_text(json.dumps({"latest_strict_attempt": "failed"}), encoding="utf-8")
    def forbidden(*args, **kwargs):
        pytest.fail("A stale descriptor table reached deserialization")
    monkeypatch.setattr(pd, "read_csv", forbidden)
    monkeypatch.setattr(pd, "read_pickle", forbidden)
    with pytest.raises(FeatureArtifactValidationError, match="stale"):
        load_artifact(artifact, allow_pickle=True)


def test_tampered_canonical_pickle_rejected_before_deserialization(workflow_root, monkeypatch):
    from hddflyzer.results import KIND_DESCRIPTOR_TABLE, ResultArtifact, load_artifact

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    path = Path(get_features_path("synthetic")) / "features.pkl"
    path.write_bytes(b"tampered pickle")
    artifact = ResultArtifact(path, "features/full/features.pkl", "chem", KIND_DESCRIPTOR_TABLE)
    def forbidden(*args, **kwargs):
        pytest.fail("Tampered pickle reached deserialization")
    monkeypatch.setattr(pd, "read_pickle", forbidden)
    with pytest.raises(FeatureArtifactValidationError, match="pickle byte fingerprint"):
        load_artifact(artifact, allow_pickle=True)


def test_distribution_rejects_stale_matrix(workflow_root):
    from hddflyzer.viz.distributions import build_long_df

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    assert len(build_long_df(["synthetic"], ["MW"])) == 5
    base = Path(get_features_path("synthetic"))
    (base / ATTEMPT_STATUS_FILENAME).write_text(json.dumps({"latest_strict_attempt": "failed"}), encoding="utf-8")
    with pytest.raises(FeatureArtifactValidationError, match="stale"):
        build_long_df(["synthetic"], ["MW"])


@pytest.mark.parametrize("source_kind", ["viz_inputs", "loaded", "tag"])
def test_hddf_scatter_rejects_stale_sources(workflow_root, monkeypatch, source_kind):
    from hddflyzer.results import KIND_DESCRIPTOR_TABLE, ResultArtifact, load_artifact
    from hddflyzer.viz import correlations
    from hddflyzer.viz.inputs import VizInputs

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    path = base / "features.csv"
    artifact = ResultArtifact(path, "features/full/features.csv", "chem", KIND_DESCRIPTOR_TABLE)
    source = {"viz_inputs": VizInputs("chem", base.parent.parent, (path,)),
              "loaded": load_artifact(artifact), "tag": "synthetic"}[source_kind]
    (base / ATTEMPT_STATUS_FILENAME).write_text(json.dumps({"latest_strict_attempt": "failed"}), encoding="utf-8")
    def forbidden(*args, **kwargs):
        pytest.fail("Stale source reached plotting")
    monkeypatch.setattr(correlations.plt, "subplots", forbidden)
    assert correlations.plot_hddf_scatters(source) is False


def test_retained_loaded_artifact_rejected_after_successful_replacement(workflow_root, monkeypatch):
    from hddflyzer.results import KIND_DESCRIPTOR_TABLE, ResultArtifact, load_artifact
    from hddflyzer.viz import correlations

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    artifact = ResultArtifact(base / "features.csv", "features/full/features.csv", "chem", KIND_DESCRIPTOR_TABLE)
    old = load_artifact(artifact)
    _write_registry(rows=[("001", "CCCC"), ("NA", "c1ccccc1")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    def forbidden(*args, **kwargs):
        pytest.fail("Old in-memory descriptor values reached plotting")
    monkeypatch.setattr(correlations.plt, "subplots", forbidden)
    assert correlations.plot_hddf_scatters(old) is False


def test_legacy_opt_in_cannot_bypass_strict_marker(workflow_root):
    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    (base / ATTEMPT_STATUS_FILENAME).write_text(json.dumps({"latest_strict_attempt": "failed"}), encoding="utf-8")
    with pytest.raises(FeatureArtifactValidationError, match="stale"):
        load_features_table("synthetic", allow_legacy=True)


def test_stale_consumers_after_real_failed_recalculation_and_recovery(workflow_root):
    from hddflyzer.io import load_features
    from hddflyzer.results import KIND_DESCRIPTOR_TABLE, ResultArtifact, load_artifact
    from hddflyzer.viz.distributions import build_long_df

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    base = Path(get_features_path("synthetic"))
    pickle = ResultArtifact(base / "features.pkl", "features/full/features.pkl",
                            "chem", KIND_DESCRIPTOR_TABLE)
    previous = (base / "features.pkl").read_bytes()
    _write_registry(rows=[("001", "CCO"), ("001", "CCC")])
    assert not run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    assert (base / "features.pkl").read_bytes() == previous
    for consume in (
        lambda: load_features("synthetic", base_dir=str(workflow_root)),
        lambda: load_artifact(pickle, allow_pickle=True),
        lambda: build_long_df(["synthetic"], ["MW"]),
    ):
        with pytest.raises(FeatureArtifactValidationError, match="stale"):
            consume()
    _write_registry(rows=[("001", "CCO"), ("NA", "CCC")])
    assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    assert load_features("synthetic", base_dir=str(workflow_root))["identifier"].tolist() == ["001", "NA"]
    assert load_artifact(pickle, allow_pickle=True).data["identifier"].tolist() == ["001", "NA"]
    assert len(build_long_df(["synthetic"], ["MW"])) == 2


def test_repeated_diagnostics_preserve_pickle_options_and_prior_evidence(workflow_root):
    _write_registry(rows=[("001", "CCO")])
    base = Path(get_features_path("synthetic"))
    assert run_descriptor_workflow("synthetic", profile=_profile(), diagnostic=True)
    first = next((base / "diagnostic").iterdir())
    original = {p.name: p.read_bytes() for p in first.iterdir()}
    assert "features.pkl" not in original
    assert run_descriptor_workflow(
        "synthetic", profile=_profile(), diagnostic=True, save_pickle=True
    )
    attempts = set((base / "diagnostic").iterdir())
    assert len(attempts) == 2
    second = (attempts - {first}).pop()
    assert {p.name: p.read_bytes() for p in first.iterdir()} == original
    assert (second / "features.pkl").exists()
    a = json.loads((first / RESULTS_FILENAME).read_text())
    b = json.loads((second / RESULTS_FILENAME).read_text())
    assert a["engine_result_canonical_sha256"] == b["engine_result_canonical_sha256"]
    assert a["input_canonical_sha256"] == b["input_canonical_sha256"]
    assert not (base / "features.csv").exists()
    assert not (base / ATTEMPT_STATUS_FILENAME).exists()


def test_repeated_diagnostics_preserve_distinct_profile_provenance(workflow_root, tmp_path):
    import hashlib

    _write_registry(rows=[("A", "CCO")])
    base = Path(get_features_path("synthetic"))
    path = tmp_path / "profile.json"
    document = {
        "schema_version": "1.0", "identifier": "same-calculation", "version": "1",
        "profile_type": "custom", "status": "executable", "descriptors": ["MW"],
        "selection_rationale": "First documented purpose.",
    }
    expected = {}
    for rationale in ("First documented purpose.", "Second documented purpose."):
        document["selection_rationale"] = rationale
        path.write_text(json.dumps(document), encoding="utf-8")
        expected[rationale] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert run_descriptor_workflow("synthetic", profile_file=path, diagnostic=True)
    results = [json.loads(p.read_text()) for p in (base / "diagnostic").glob("*/descriptor_results.json")]
    assert len(results) == 2
    assert len({r["engine_result_canonical_sha256"] for r in results}) == 1
    assert {r["selection_provenance"]["selection_rationale"]: r["profile_file_sha256"] for r in results} == expected


def test_repeated_failed_strict_attempts_retain_distinct_evidence(workflow_root):
    _write_registry(rows=[("bad", "C1CC")])
    base = Path(get_features_path("synthetic"))
    markers = []
    for save_pickle in (False, True):
        assert not run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=save_pickle)
        marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text())
        assert marker["latest_strict_attempt"] == "failed_incomplete"
        assert marker["consumer_ready"] is False
        markers.append(marker)
    assert markers[0]["engine_result_canonical_sha256"] == markers[1]["engine_result_canonical_sha256"]
    assert markers[0]["evidence_path"] != markers[1]["evidence_path"]
    assert not (base / markers[0]["evidence_path"] / "features.pkl").exists()
    assert (base / markers[1]["evidence_path"] / "features.pkl").exists()
    assert len(list((base / "failed").iterdir())) == 2
    assert not (base / "features.csv").exists()


@pytest.mark.parametrize("defect", [
    "diagnostic_envelope", "engine_schema", "missing_batch", "engine_hash",
    "context_hash", "context_conflict", "input_hash", "input_identity",
    "cell_state", "cell_value", "cell_parameters", "cell_order", "summary",
    "metadata_count", "metadata_profile", "malformed_hashes", "malformed_table",
])
def test_strict_reader_rejects_inconsistent_documents(workflow_root, defect):
    """Rehash bytes to isolate document semantics from file-integrity checks."""
    import hashlib

    _write_registry(rows=[("001", "CCO"), ("NA", "CCC")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    base = Path(get_features_path("synthetic"))
    rp = base / RESULTS_FILENAME
    mp = base / "features_metadata.json"
    ap = base / ATTEMPT_STATUS_FILENAME
    result, meta, attempt = [json.loads(p.read_text(encoding="utf-8")) for p in (rp, mp, ap)]
    engine = result["engine_result"]
    context = engine["execution_context"]
    audit = result["registry_audit"]
    cell = engine["molecules"][0]["descriptors"][0]
    if defect == "diagnostic_envelope":
        result.update(artifact_status="diagnostic_partial", consumer_ready=False)
    elif defect == "engine_schema":
        engine["schema_version"] = "1.0"
    elif defect == "missing_batch":
        del engine["molecules"]
    elif defect == "engine_hash":
        cell["value"] += 1
    elif defect == "context_hash":
        context["environment"]["python"] = "different"
        engine["environment"] = context["environment"]
    elif defect == "context_conflict":
        engine["execution_mode"] = "diagnostic"
    elif defect == "input_hash":
        audit["registry_path"] = "different"
    elif defect == "input_identity":
        audit["records"][0]["identifier"] = "wrong"
        audit["canonical_sha256"] = workflow._canonical_sha256({
            k: v for k, v in audit.items() if k != "canonical_sha256"
        })
        result["input_canonical_sha256"] = meta["input_canonical_sha256"] = audit["canonical_sha256"]
    elif defect == "cell_state":
        cell["status"] = "non_finite"
    elif defect == "cell_value":
        cell["value"] = True
    elif defect == "cell_parameters":
        cell["parameters"] = {"invented": True}
    elif defect == "cell_order":
        engine["molecules"][0]["descriptors"].reverse()
    elif defect == "summary":
        engine["summary"]["calculated_zero_count"] += 1
    elif defect == "metadata_count":
        meta["n_features"] = 3
    elif defect == "metadata_profile":
        meta["profile"]["version"] = "different"
    elif defect == "malformed_hashes":
        meta["file_byte_sha256"] = []
    elif defect == "malformed_table":
        result["output_table"] = []
    if defect != "engine_hash":
        digest = workflow._canonical_sha256(engine)
        result["engine_result_canonical_sha256"] = digest
        meta["engine_result_canonical_sha256"] = digest
        attempt["engine_result_canonical_sha256"] = digest
    rp.write_text(json.dumps(result), encoding="utf-8")
    if defect != "malformed_hashes":
        meta["file_byte_sha256"][RESULTS_FILENAME] = hashlib.sha256(rp.read_bytes()).hexdigest()
    mp.write_text(json.dumps(meta), encoding="utf-8")
    ap.write_text(json.dumps(attempt), encoding="utf-8")
    with pytest.raises(FeatureArtifactValidationError):
        load_features_table("synthetic")


def _rehash_matrix(base, filename):
    """Change only byte digests, never the authoritative engine cells."""
    import hashlib
    mp = base / "features_metadata.json"
    rp = base / RESULTS_FILENAME
    meta = json.loads(mp.read_text(encoding="utf-8"))
    digest = hashlib.sha256((base / filename).read_bytes()).hexdigest()
    meta["file_byte_sha256"][filename] = digest
    if filename == "features.csv":
        result = json.loads(rp.read_text(encoding="utf-8"))
        result["output_table"]["csv_byte_sha256"] = digest
        rp.write_text(json.dumps(result), encoding="utf-8")
        meta["file_byte_sha256"][RESULTS_FILENAME] = hashlib.sha256(rp.read_bytes()).hexdigest()
    mp.write_text(json.dumps(meta), encoding="utf-8")
    return meta


@pytest.mark.parametrize("filename,defect", [
    (filename, defect) for filename in ("features.csv", "features.pkl")
    for defect in ("value", "identifier", "smiles", "order", "nonfinite", "missing", "bool")
] + [("features.pkl", "numeric_string"), ("features.pkl", "index")])
def test_r09_rehashed_matrix_disagrees_with_engine(workflow_root, filename, defect):
    from hddflyzer.io.readers import read_feature_path, validate_feature_path

    _write_registry(rows=[("001", "CCO"), ("NA", "CCCC")])
    assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    base = Path(get_features_path("synthetic"))
    path = base / filename
    df = read_feature_path(path, allow_pickle=True)
    if defect == "value":
        df.loc[0, "MW"] += 0.000000000001
    elif defect == "identifier":
        df.loc[0, "identifier"] = "1"
    elif defect == "smiles":
        df.loc[0, "SMILES"] = "OCC"
    elif defect == "order":
        df = df.iloc[::-1].reset_index(drop=True)
    elif defect == "nonfinite":
        df.loc[0, "MW"] = float("inf")
    elif defect == "missing":
        df.loc[0, "MW"] = float("nan")
    elif defect == "bool":
        df["RingCount"] = False
    elif defect == "numeric_string":
        df["MW"] = df["MW"].astype(str)
    elif defect == "index":
        df.index = pd.Index([2, 3])
    if filename.endswith("csv"):
        df.to_csv(path, index=False)
    else:
        df.to_pickle(path)
    _rehash_matrix(base, filename)
    if filename.endswith("csv"):
        with pytest.raises(FeatureArtifactValidationError, match="Descriptor table"):
            validate_feature_path(path)
    with pytest.raises(FeatureArtifactValidationError, match="Descriptor table"):
        read_feature_path(path, allow_pickle=True)


@pytest.mark.parametrize("filename", ["features.csv", "features.pkl"])
@pytest.mark.parametrize("prior", [False, True])
def test_r09_reject_staged_corruption_before_promotion(workflow_root, monkeypatch, filename, prior):
    _write_registry(rows=[("001", "CCO"), ("NA", "CCCC")])
    base = Path(get_features_path("synthetic"))
    if prior:
        assert run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    paths = [base / name for name in ("features.csv", "features.pkl", RESULTS_FILENAME,
                                      "features_metadata.json")]
    paths += [Path(get_dataset_path("synthetic", name)) for name in (
        "manifest.json", "workflow_summary.md",
    )]
    before = {p: p.read_bytes() for p in paths if p.exists()}
    original = workflow._write_staged_artifacts

    def corrupt(directory, *args, **kwargs):
        files, _metadata = original(directory, *args, **kwargs)
        path = Path(directory) / filename
        df = (pd.read_pickle(path) if filename.endswith("pkl") else
              pd.read_csv(path, dtype={"SMILES": str, "identifier": str},
                          keep_default_na=False, float_precision="round_trip"))
        df.loc[0, "MW"] += 1
        if filename.endswith("pkl"):
            df.to_pickle(path)
        else:
            df.to_csv(path, index=False)
        return files, _rehash_matrix(Path(directory), filename)

    monkeypatch.setattr(workflow, "_write_staged_artifacts", corrupt)
    def forbidden(*args, **kwargs):
        pytest.fail("Corrupt staging reached publication")
    monkeypatch.setattr(workflow, "_publish_normal", forbidden)
    assert not run_descriptor_workflow("synthetic", profile=_profile(), save_pickle=True)
    assert {p: p.read_bytes() for p in paths if p.exists()} == before
    marker = json.loads((base / ATTEMPT_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert marker["latest_strict_attempt"] == "publication_failed"
    assert marker["consumer_ready"] is False


def test_r09_exact_cells_and_pickle_trust(workflow_root, monkeypatch):
    from hddflyzer.io.readers import read_feature_path, validate_feature_path

    _write_registry(rows=[("001", "CCO"), ("NA", "CCN"), ("03", "c1ccccc1")])
    assert run_descriptor_workflow("synthetic", profile=_profile(("MolLogP", "MW", "RingCount")), save_pickle=True)
    base = Path(get_features_path("synthetic"))
    engine = json.loads((base / RESULTS_FILENAME).read_text(encoding="utf-8"))["engine_result"]
    expected = [(m["raw_smiles"], m["identifier"], *(c["value"] for c in m["descriptors"]))
                for m in engine["molecules"]]
    for filename in ("features.csv", "features.pkl"):
        df = read_feature_path(base / filename, allow_pickle=True)
        assert list(df.itertuples(index=False, name=None)) == expected
    def forbidden(*args, **kwargs):
        pytest.fail("Pickle deserialized without trust opt-in")
    monkeypatch.setattr(pd, "read_pickle", forbidden)
    assert validate_feature_path(base / "features.pkl")["consumer_ready"] is True
    with pytest.raises(ValueError, match="disabled by default"):
        read_feature_path(base / "features.pkl")


@pytest.mark.parametrize("consumer", ["pca", "base_stats", "hddf_stats"])
def test_r09_consumers_use_exact_canonical_values(workflow_root, monkeypatch, consumer):
    from hddflyzer.chem import stats
    from hddflyzer.dimred import pca
    from hddflyzer.io.readers import read_feature_path

    _write_registry(rows=[("001", "CCO"), ("NA", "CCN"), ("03", "c1ccccc1")])
    assert run_descriptor_workflow("synthetic", profile=_profile(("MolLogP", "MW")))
    expected = read_feature_path(Path(get_features_path("synthetic")) / "features.csv")
    if consumer == "pca":
        def check(df, *args, **kwargs):
            pd.testing.assert_frame_equal(df, expected, check_exact=True)
            return True
        monkeypatch.setattr(pca, "compute_pca", check)
        assert pca.run("synthetic")
    else:
        # Exercise the consumer input boundary with supported descriptors;
        # this is not authorization to change the real BASE/HDDF schemas.
        columns = ["MolLogP", "MW"]
        monkeypatch.setattr(stats, "load_descriptor_config", lambda **kw: (columns, {}))
        monkeypatch.setattr(stats, "HDDF_COLUMNS", columns)
        def check(df, *args, **kwargs):
            pd.testing.assert_frame_equal(df, expected[columns], check_exact=True)
            return None, None, pd.DataFrame(), {}
        monkeypatch.setattr(stats, "calculate_correlations", check)
        assert not (stats.run_base_stats if consumer == "base_stats" else stats.run_hddf_stats)("synthetic")


def _external_profile_bytes(descriptors=("MW", "RingCount")):
    return (json.dumps({
        "schema_version": "1.0", "identifier": "source-snapshot",
        "version": "1", "profile_type": "custom", "status": "executable",
        "selection_rationale": "Selección explícita",
        "descriptors": list(descriptors),
    }, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\r\n").encode("utf-8")


def _published_descriptor_document():
    return json.loads((Path(get_features_path("synthetic")) / RESULTS_FILENAME).read_text(encoding="utf-8"))


def test_profile_source_snapshot_hash_uses_exact_parsed_bytes(tmp_path, monkeypatch):
    import hashlib

    path = tmp_path / "profile.json"
    original = _external_profile_bytes()
    replacement = _external_profile_bytes(("MolLogP",))
    path.write_bytes(original)
    reads = []

    # Simulate replacement immediately after either form of the first read.
    # The hash must describe the original bytes, including CRLF and UTF-8.
    def replace_after_read(read):
        def wrapped(self, *args, **kwargs):
            value = read(self, *args, **kwargs)
            if self == path:
                reads.append(self)
                self.write_bytes(replacement)
            return value
        return wrapped

    monkeypatch.setattr(Path, "read_text", replace_after_read(Path.read_text))
    monkeypatch.setattr(Path, "read_bytes", replace_after_read(Path.read_bytes))
    definition, digest = workflow.resolve_profile_selection(profile_file=path)
    assert [member.reference for member in definition.members] == ["MW", "RingCount"]
    assert digest == hashlib.sha256(original).hexdigest()
    assert reads == [path]


def test_file_profile_provenance_agrees_across_api_cli_and_pipeline(
    workflow_root, tmp_path, monkeypatch,
):
    import hashlib

    from hddflyzer.pipeline import run_pipeline

    _write_registry(rows=[("001", "CCO"), ("NA", "c1ccccc1")])
    path = tmp_path / "profile.json"
    raw = _external_profile_bytes()
    path.write_bytes(raw)
    selected, calculated = [], []
    original_select = workflow.resolve_profile_selection
    original_calculate = DescriptorEngine.calculate_batch

    def select(*args, **kwargs):
        result = original_select(*args, **kwargs)
        selected.append(result[0])
        return result

    def calculate(self, inputs, profile, *args, **kwargs):
        calculated.append(profile)
        return original_calculate(self, inputs, profile, *args, **kwargs)

    monkeypatch.setattr(workflow, "resolve_profile_selection", select)
    monkeypatch.setattr(DescriptorEngine, "calculate_batch", calculate)
    documents = []
    assert feature_engineering.run("synthetic", profile_file=str(path))
    documents.append(_published_descriptor_document())
    monkeypatch.setattr(sys, "argv", ["hddflyzer", "chem", "features", "synthetic", "--profile-file", str(path)])
    cli.main()
    documents.append(_published_descriptor_document())
    assert run_pipeline("synthetic", stage_names=["chem.features"], profile_file=str(path))[0].ok
    documents.append(_published_descriptor_document())
    monkeypatch.setattr(sys, "argv", ["hddflyzer", "pipeline", "run", "synthetic", "--stages", "chem.features", "--profile-file", str(path)])
    cli.main()
    documents.append(_published_descriptor_document())

    assert [doc["profile_file_sha256"] for doc in documents] == [hashlib.sha256(raw).hexdigest()] * 4
    assert len({doc["engine_result_canonical_sha256"] for doc in documents}) == 1
    assert all(doc["engine_result"] == documents[0]["engine_result"] for doc in documents)
    assert len(selected) == len(calculated) == 4
    assert all(selection is calculation for selection, calculation in zip(selected, calculated))
    assert load_features_table("synthetic")[0]["identifier"].tolist() == ["001", "NA"]


def test_pipeline_retains_selected_profile_after_source_removal(workflow_root, tmp_path, monkeypatch):
    import hashlib

    from hddflyzer.pipeline import orchestrator

    _write_registry(rows=[("A", "CCO")])
    path = tmp_path / "profile.json"
    raw = _external_profile_bytes()
    path.write_bytes(raw)
    validate = orchestrator._validate_stage_compatibility

    def remove_after_preflight(*args, **kwargs):
        validate(*args, **kwargs)
        path.unlink()

    monkeypatch.setattr(orchestrator, "_validate_stage_compatibility", remove_after_preflight)
    result = orchestrator.run_pipeline("synthetic", stage_names=["chem.features"], profile_file=str(path))
    assert result[0].ok
    assert not path.exists()
    assert _published_descriptor_document()["profile_file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert list(load_features_table("synthetic")[0].columns) == ["SMILES", "identifier", "MW", "RingCount"]


def test_pipeline_in_memory_profile_has_no_file_provenance(workflow_root):
    from hddflyzer.pipeline import run_pipeline

    _write_registry(rows=[("A", "CCO")])
    profile = _profile()
    assert run_pipeline("synthetic", stage_names=["chem.features"], profile=profile)[0].ok
    assert _published_descriptor_document()["profile_file_sha256"] is None


def test_pipeline_order_real_feature_and_curation_stages(workflow_root):
    from hddflyzer.pipeline import run_pipeline

    _write_registry()
    names = ["chem.features", "chem.curate_features"]
    profile = _profile()
    results = run_pipeline("synthetic", stage_names=names, profile=profile)
    assert [result.name for result in results] == names
    assert all(result.ok for result in results)
    assert Path(get_path("features_curated", "synthetic", "features_ml.csv")).exists()
    prior = {path: path.read_bytes() for path in workflow_root.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="chem.features must precede chem.curate_features"):
        run_pipeline("synthetic", stage_names=list(reversed(names)), profile=profile)
    assert {path: path.read_bytes() for path in workflow_root.rglob("*") if path.is_file()} == prior


@pytest.mark.parametrize("consumer,columns,requirement", [
    ("dimred.pca", ("MW", "RingCount"), "Desirability_Profile"),
    ("chem.stats.base", ("MW", "RingCount"), "missing columns"),
    ("chem.stats.hddf", ("MW", "RingCount"), "missing columns"),
    ("dimred.tsne.features", ("MW",), "at least 2 recognized"),
    ("dimred.umap.features", ("MW",), "at least 2 recognized"),
    ("dimred.tsne.pruning", ("MW",), "at least 2 input"),
    ("dimred.umap.pruning", ("MW",), "at least 2 input"),
])
@pytest.mark.parametrize("recalculate", [True, False])
def test_pipeline_consumer_schema_preflight_real_artifacts(
    workflow_root, consumer, columns, requirement, recalculate,
):
    from hddflyzer.pipeline import run_pipeline

    _write_registry()
    profile = _profile(columns)
    assert run_descriptor_workflow("synthetic", profile=profile, save_pickle=True)
    # Curation is a real earlier stage, not a mocked side effect.
    stages = ["chem.curate_features", consumer]
    options = {}
    if recalculate:
        stages.insert(0, "chem.features")
        options["profile"] = profile
    before = {p: p.read_bytes() for p in workflow_root.rglob("*") if p.is_file()}
    before_dirs = {p for p in workflow_root.rglob("*") if p.is_dir()}
    with pytest.raises(ValueError, match=consumer.replace(".", r"\.")) as exc:
        run_pipeline("synthetic", stage_names=stages, continue_on_error=True, **options)
    assert requirement in str(exc.value)
    assert {p: p.read_bytes() for p in workflow_root.rglob("*") if p.is_file()} == before
    assert {p for p in workflow_root.rglob("*") if p.is_dir()} == before_dirs


def test_pipeline_incompatible_pca_first_run_does_not_publish(workflow_root):
    from hddflyzer.pipeline import run_pipeline

    _write_registry()
    before = {p: p.read_bytes() for p in workflow_root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match=r"dimred\.pca.*Desirability_Profile"):
        run_pipeline("synthetic", stage_names=["chem.features", "dimred.pca"], profile=_profile())
    assert {p: p.read_bytes() for p in workflow_root.rglob("*") if p.is_file()} == before


def test_pipeline_existing_matrix_curation_without_profile(workflow_root):
    from hddflyzer.pipeline import run_pipeline

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    results = run_pipeline("synthetic", stage_names=["chem.curate_features"])
    assert len(results) == 1 and results[0].ok
    assert Path(get_path("features_curated", "synthetic", "features_ml.csv")).is_file()


@pytest.mark.parametrize("stale", [False, True])
def test_pipeline_consumer_only_rejects_missing_or_stale_before_execution(workflow_root, stale):
    from hddflyzer.pipeline import run_pipeline

    _write_registry()
    if stale:
        assert run_descriptor_workflow("synthetic", profile=_profile())
        marker = Path(get_features_path("synthetic")) / ATTEMPT_STATUS_FILENAME
        attempt = json.loads(marker.read_text(encoding="utf-8"))
        attempt["consumer_ready"] = False
        marker.write_text(json.dumps(attempt), encoding="utf-8")
    before = {p: p.read_bytes() for p in workflow_root.rglob("*") if p.is_file()}
    with pytest.raises((FileNotFoundError, FeatureArtifactValidationError)):
        run_pipeline("synthetic", stage_names=["chem.curate_features"])
    assert {p: p.read_bytes() for p in workflow_root.rglob("*") if p.is_file()} == before


def test_pipeline_rechecks_actual_schema_before_each_consumer(workflow_root, monkeypatch):
    from hddflyzer.chem import feature_curation
    from hddflyzer.pipeline import run_pipeline

    _write_registry()
    assert run_descriptor_workflow("synthetic", profile=_profile())
    original = feature_curation.run

    def curate_then_replace(tag):
        assert original(tag)
        # Simulate a valid replacement between preflight and the next consumer.
        assert run_descriptor_workflow(tag, profile=_profile(("MW",)))
        return True

    monkeypatch.setattr(feature_curation, "run", curate_then_replace)
    results = run_pipeline("synthetic", stage_names=["chem.curate_features", "dimred.tsne.features"])
    assert [result.ok for result in results] == [True, False]
    assert "at least 2 recognized" in results[-1].message
    assert not Path(get_path("tsne", "synthetic", "features")).exists()


# A06: matrix-dependent statistics, pruning selections and projections.
@pytest.fixture
def derived_chain(workflow_root, monkeypatch):
    from hddflyzer.chem import pruning, stats
    from hddflyzer.io import load_selected_features

    rows = [(f"{i:03d}", smiles) for i, smiles in enumerate([
        "CCO", "c1ccccc1", "CC(=O)O", "CCN", "C1CCCCC1", "CCCC", "CCOC",
        "CC(O)CO", "c1ccncc1", "CC(C)C", "O=C=O", "CC(=O)NC",
    ])]
    _write_registry(rows=rows)
    profile = _profile(("MW", "RingCount", "TPSA"))
    assert run_descriptor_workflow("synthetic", profile=profile)
    # Exercise real BASE stats with a restricted existing, supported set;
    # no pending historical descriptors are promoted to make a fixture.
    monkeypatch.setattr(stats, "load_descriptor_config", lambda **kwargs: (
        ["MW", "RingCount", "TPSA"], {},
    ))
    assert stats.run_base_stats("synthetic")
    assert pruning.run("synthetic", threshold=1.0)
    assert len(load_selected_features("synthetic")) >= 2
    return workflow_root / "synthetic", profile, rows


def _derived_bytes(root):
    return {p: p.read_bytes() for folder in ("features/correlations", "features/pruning", "dimred")
            for p in (root / folder).rglob("*") if p.is_file()}


@pytest.mark.parametrize("change", ["profile", "population", "order", "failed_attempt"])
def test_a06_stale_chain_rejected_and_preserved(derived_chain, change):
    from hddflyzer.chem import pruning
    from hddflyzer.io import load_selected_features
    from hddflyzer.results.workflow_run import load_workflow_run

    root, profile, rows = derived_chain
    old_run = load_workflow_run("synthetic")
    prior = _derived_bytes(root)
    old_metadata = old_run.artifact(required="pruning_metadata.json")
    if change == "profile":
        assert run_descriptor_workflow("synthetic", profile=_profile(("MW", "RingCount")))
    elif change == "population":
        _write_registry(rows=rows[:-1])
        assert run_descriptor_workflow("synthetic", profile=profile)
    elif change == "order":
        _write_registry(rows=list(reversed(rows)))
        assert run_descriptor_workflow("synthetic", profile=profile)
    else:
        _write_registry(rows=rows + [rows[0]])
        assert not run_descriptor_workflow("synthetic", profile=profile)
    assert not pruning.run("synthetic")
    with pytest.raises(FeatureArtifactValidationError):
        load_selected_features("synthetic")
    with pytest.raises(FeatureArtifactValidationError):
        load_selected_features("synthetic", allow_legacy=True)
    from hddflyzer.results.artifacts import load_artifact
    with pytest.raises(FeatureArtifactValidationError):
        load_artifact(old_metadata)
    assert not any("features/correlations/" in p.replace("\\", "/") or
                   "features/pruning/" in p.replace("\\", "/") for p in old_run.current_outputs)
    update_manifest("synthetic", "data.prepare", [])
    manifest = json.loads((root / "manifest.json").read_text())
    assert not any("features/correlations/" in p.replace("\\", "/") or
                   "features/pruning/" in p.replace("\\", "/") for p in manifest["current_outputs"])
    assert any(op["operation"] == "chem.pruning" for op in manifest["operations"])
    assert _derived_bytes(root) == prior


def test_a06_identical_recalculation_and_regeneration(derived_chain):
    from hddflyzer.chem import pruning, stats
    from hddflyzer.io import load_selected_features
    from hddflyzer.results.workflow_run import load_workflow_run

    _root, profile, rows = derived_chain
    selected = load_selected_features("synthetic")
    assert run_descriptor_workflow("synthetic", profile=profile, save_pickle=True)
    assert load_selected_features("synthetic") == selected
    assert any("selected_features.txt" in p for p in load_workflow_run("synthetic").current_outputs)
    _write_registry(rows=rows[:-1])
    assert run_descriptor_workflow("synthetic", profile=profile)
    assert stats.run_base_stats("synthetic")
    with pytest.raises(FeatureArtifactValidationError):
        load_selected_features("synthetic")
    assert pruning.run("synthetic", threshold=1.0)
    assert len(load_selected_features("synthetic")) >= 2


@pytest.mark.parametrize("relative,edit", [
    ("features/correlations/base_correlation_stats.csv", "bytes"),
    ("features/correlations/base_correlation_metadata.json", "legacy"),
    ("features/pruning/selected_features.txt", "bytes"),
    ("features/pruning/pruning_metadata.json", "legacy"),
    ("features/correlations/base_correlation_metadata.json", "bytes"),
])
def test_a06_modified_or_unverified_intermediate_rejected(derived_chain, relative, edit):
    from hddflyzer.chem import pruning
    from hddflyzer.io import load_selected_features
    from hddflyzer.results.workflow_run import load_workflow_run

    root, _, _ = derived_chain
    path = root / relative
    if edit == "legacy":
        doc = json.loads(path.read_text())
        doc.pop("source_matrix", None)
        path.write_text(json.dumps(doc))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    prior = _derived_bytes(root)
    with pytest.raises(FeatureArtifactValidationError):
        load_selected_features("synthetic")
    if relative.endswith("stats.csv") or edit == "legacy" and "correlation" in relative:
        assert not pruning.run("synthetic")
    assert _derived_bytes(root) == prior
    assert not any("selected_features.txt" in p for p in load_workflow_run("synthetic").current_outputs)


@pytest.mark.parametrize("kind", ["tsne", "umap"])
def test_a06_pruning_projection_provenance_and_stale_consumers(derived_chain, kind, monkeypatch):
    import importlib

    import numpy as np

    from hddflyzer.chem import pruning
    from hddflyzer.results.artifacts import load_artifact
    from hddflyzer.results.workflow_run import load_workflow_run

    root, profile, rows = derived_chain
    module = importlib.import_module(f"hddflyzer.dimred.{kind}")
    plots = importlib.import_module(f"hddflyzer.viz.{kind}_plots")
    # Test the real I/O and preprocessing boundary, not the optional numerical
    # embedding backend. UMAP is not required for these provenance tests.
    calls = []
    def embedding(X, *args, **kwargs):
        calls.append(X.copy())
        return np.column_stack((np.arange(len(X)), np.arange(len(X)) ** 2))
    monkeypatch.setattr(module, f"_run_{kind}", embedding)
    if kind == "umap":
        monkeypatch.setattr(module, "_UMAP_AVAILABLE", True)
        options = {"n_neighbors_list": [3], "min_dist_list": [0.1], "min_samples": 3}
    else:
        options = {"perplexities": [5], "min_samples": 3}
    assert module.run_pruning("synthetic", **options)
    assert len(calls) == 1
    run = load_workflow_run("synthetic")
    artifact = run.artifact(required=f"{kind}_pruning_coordinates.csv")
    assert len(load_artifact(artifact).data) == len(rows)
    # Change pruning options on the same matrix: the intermediate is current,
    # but the projection's exact parent is no longer the one that produced it.
    assert pruning.run("synthetic", threshold=0.95)
    with pytest.raises(FeatureArtifactValidationError):
        load_artifact(artifact)
    plot = getattr(plots, f"plot_{kind}_pruning")
    assert not plot("synthetic")
    assert module.run_pruning("synthetic", **options)
    assert len(calls) == 2
    _write_registry(rows=rows[:-1])
    assert run_descriptor_workflow("synthetic", profile=profile)
    prior = _derived_bytes(root)
    assert not module.run_pruning("synthetic", **options)
    assert len(calls) == 2
    assert not plot("synthetic")
    assert _derived_bytes(root) == prior


def test_a06_old_selected_text_requires_explicit_legacy(workflow_root):
    from hddflyzer.io import load_selected_features
    path = Path(get_path("feature_pruning", "synthetic", "selected_features.txt"))
    path.parent.mkdir(parents=True)
    path.write_text("Total: 2\nMW\nTPSA\n")
    with pytest.raises(FeatureArtifactValidationError):
        load_selected_features("synthetic")


def test_a06_parent_change_during_pruning_does_not_relabel_output(derived_chain, monkeypatch):
    from hddflyzer.chem import pruning

    root, _, _ = derived_chain
    before = {p: p.read_bytes() for p in (root / "features/pruning").iterdir()}
    original = pruning.prune_from_correlation_stats
    def change_parent(frame, threshold):
        result = original(frame, threshold)
        path = root / "features/correlations/base_correlation_stats.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        return result
    monkeypatch.setattr(pruning, "prune_from_correlation_stats", change_parent)
    assert not pruning.run("synthetic")
    assert {p: p.read_bytes() for p in before} == before


def test_a06_pipeline_pruning_cannot_use_old_statistics(derived_chain):
    from hddflyzer.pipeline.orchestrator import run_pipeline

    root, profile, rows = derived_chain
    _write_registry(rows=rows[:-1])
    assert run_descriptor_workflow("synthetic", profile=profile)
    before = _derived_bytes(root)
    result = run_pipeline("synthetic", stage_names=["chem.pruning"])
    assert len(result) == 1 and not result[0].ok
    assert _derived_bytes(root) == before


@pytest.mark.parametrize("consumer", ["pca", "tsne", "umap"])
@pytest.mark.parametrize("constant", [False, True])
def test_r14_historical_projection_rejects_unclassified_before_fit(
    workflow_root, monkeypatch, capsys, consumer, constant
):
    # Schema-boundary fixture only: no candidate or HDDF index is promoted.
    from hddflyzer.dimred import pca, tsne, umap

    df = pd.DataFrame({"identifier": ["001", "NA", "003", "004"],
                       "SMILES": ["CC", "CCC", "CO", "CCO"],
                       "MW": [30., 44., 32., 46.], "RingCount": [0., 1., 2., 0.],
                       "QED": [.2, .3, .5, .6], "Desirability_Profile": [.3, .7, .4, .5],
                       "ExactMolWt": [30.] * 4 if constant else [30., 44., 32., 46.]})
    def forbidden(*args, **kwargs):
        pytest.fail("Historical projection attempted to fit an incompatible representation")
    if consumer == "pca":
        monkeypatch.setattr(pca, "PCA", forbidden)
        ok = pca.compute_pca(df, "synthetic", str(workflow_root / "pca"))
    elif consumer == "tsne":
        monkeypatch.setattr(tsne, "_load_features_dataset", lambda tag: df)
        monkeypatch.setattr(tsne, "_run_tsne", forbidden)
        ok = tsne.run_features("synthetic", perplexities=[2], min_samples=2)
    else:
        monkeypatch.setattr(umap, "_UMAP_AVAILABLE", True)
        monkeypatch.setattr(umap, "_load_dataset", lambda tag: df)
        monkeypatch.setattr(umap, "_run_umap", forbidden)
        ok = umap.run_features("synthetic", n_neighbors_list=[2], min_dist_list=[.1], min_samples=2)
    assert ok is False
    assert "unclassified descriptors: ExactMolWt" in capsys.readouterr().out
    assert not workflow_root.exists()


@pytest.fixture
def source_checkout(tmp_path, monkeypatch):
    """Use a real isolated Git checkout, not the repository running pytest."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("Git executable unavailable")
    for key in tuple(workflow.os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)

    root = tmp_path / "source checkout"
    root.mkdir()
    module = root / "hddflyzer" / "chem" / "descriptor_workflow.py"
    module.parent.mkdir(parents=True)
    module.write_text("# tracked source\n", encoding="utf-8")

    def git(*args, cwd=root):
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True,
            encoding="utf-8",
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Test source")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "core.autocrlf", "false")
    git("add", "--", module.relative_to(root).as_posix())
    git("commit", "-qm", "source fixture")
    monkeypatch.setattr(workflow, "__file__", str(module))
    return root, module, git


@pytest.mark.parametrize("change", ["clean", "modified", "untracked"])
def test_r18_source_checkout_provenance(source_checkout, change):
    _root, module, git = source_checkout
    # Git configuration must not suppress untracked-file detection.
    git("config", "status.showUntrackedFiles", "no")
    if change == "modified":
        module.write_text("# changed source\n", encoding="utf-8")
    elif change == "untracked":
        (module.parent / "new_source.py").write_text("# new source\n", encoding="utf-8")
    assert workflow._source_control_state() == {
        "commit": git("rev-parse", "HEAD"), "dirty": change != "clean"
    }


def test_r18_installed_module_does_not_inherit_enclosing_git(source_checkout, monkeypatch):
    root, _, git = source_checkout
    module = root / "venv" / "site-packages" / "hddflyzer" / "chem" / "descriptor_workflow.py"
    module.parent.mkdir(parents=True)
    module.write_text("# installed distribution\n", encoding="utf-8")
    # Even when the surrounding repository tracks these bytes, its root is
    # not the package's source root.
    git("add", "-f", "--", module.relative_to(root).as_posix())
    monkeypatch.setattr(workflow, "__file__", str(module))
    assert workflow._source_control_state() == {"commit": None, "dirty": None}


def test_r18_untracked_module_cannot_claim_checkout_head(source_checkout):
    root, module, git = source_checkout
    git("rm", "--cached", "--", module.relative_to(root).as_posix())
    assert workflow._source_control_state() == {"commit": None, "dirty": None}


def test_r18_git_environment_cannot_redirect_provenance(source_checkout, tmp_path, monkeypatch):
    _root, _module, git = source_checkout
    other = tmp_path / "other checkout"
    other.mkdir()
    git("init", "-q", cwd=other)
    git("-c", "user.name=Other", "-c", "user.email=other@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-qm", "unrelated", cwd=other)
    expected = git("rev-parse", "HEAD")
    assert git("rev-parse", "HEAD", cwd=other) != expected
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    assert workflow._source_control_state() == {"commit": expected, "dirty": False}


def test_r18_linked_git_worktree_is_a_source_checkout(source_checkout, tmp_path, monkeypatch):
    root, module, git = source_checkout
    linked = tmp_path / "linked worktree"
    git("worktree", "add", "--detach", str(linked), "HEAD")
    monkeypatch.setattr(workflow, "__file__", str(linked / module.relative_to(root)))
    assert (linked / ".git").is_file()
    assert workflow._source_control_state() == {
        "commit": git("rev-parse", "HEAD"), "dirty": False
    }


@pytest.mark.parametrize("failure", ["missing_git", "timeout", "status_failure"])
def test_r18_unavailable_git_provenance_is_unknown(source_checkout, monkeypatch, failure):
    import subprocess

    original_run = subprocess.run

    def run(args, **kwargs):
        if failure == "missing_git":
            raise FileNotFoundError("git")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 5)
        if args[1] == "status":
            raise subprocess.CalledProcessError(1, args)
        return original_run(args, **kwargs)

    monkeypatch.setattr(workflow.subprocess, "run", run)
    assert workflow._source_control_state() == {"commit": None, "dirty": None}


def test_r18_sidecar_does_not_claim_enclosing_commit(source_checkout, workflow_root, monkeypatch):
    root, _, _ = source_checkout
    module = root / "installed" / "hddflyzer" / "chem" / "descriptor_workflow.py"
    module.parent.mkdir(parents=True)
    module.write_text("# installed source\n", encoding="utf-8")
    monkeypatch.setattr(workflow, "__file__", str(module))
    _write_registry(rows=[("001", "CCO")])
    assert run_descriptor_workflow("synthetic", profile=_profile())
    document = json.loads((Path(get_features_path("synthetic")) / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert document["source_control"] == {"commit": None, "dirty": None}
    frame, _ = load_features_table("synthetic")
    assert frame["identifier"].tolist() == ["001"]
