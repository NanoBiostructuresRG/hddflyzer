# SPDX-License-Identifier: LGPL-3.0-or-later

"""Public report and strict serialization tests for descriptor diagnostics."""

import builtins
import hashlib
import json
from collections import Counter
from dataclasses import replace

import pytest

import hddflyzer.chem.descriptors as public_descriptors
import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics
from hddflyzer.chem.descriptors import (
    AvailabilityStatus,
    DescriptorCatalog,
    DescriptorDefinition,
    DescriptorDiagnosticReport,
    DescriptorEngine,
    Dimensionality,
    ImplementationStatus,
    MoleculeInput,
    ProfileStatus,
    ScientificStatus,
    SupportStatus,
    analyze_descriptor_diagnostics,
    make_custom_profile,
)
from hddflyzer.chem.descriptors.descriptor_diagnostics import (
    ProbeObservation,
    ProbeObservationKind,
    ReplayValue,
    SharedBCUTProbe,
    SharedChargeProbe,
)

CHARGE_ID = "MinPartialCharge"
BCUT_ID = "BCUT2D_MWHI"
OTHER_ID = "FixtureScalar"
CHARGE_IDS = (
    "MinPartialCharge",
    "MaxPartialCharge",
    "MinAbsPartialCharge",
    "MaxAbsPartialCharge",
)
BCUT_IDS = (
    "BCUT2D_MWHI",
    "BCUT2D_MWLOW",
    "BCUT2D_CHGHI",
    "BCUT2D_CHGLO",
    "BCUT2D_LOGPHI",
    "BCUT2D_LOGPLOW",
    "BCUT2D_MRHI",
    "BCUT2D_MRLOW",
)
MISSING_NA = "ERROR: No Gasteiger Partial Charge parameters for Element: Na Mode: "
EVIDENCE_STATUSES = (
    "not_evaluated",
    "not_triggered",
    "suspected",
    "confirmed",
    "unresolved",
)
CELL_STATUSES = (
    "calculated",
    "not_applicable",
    "unavailable",
    "calculation_error",
    "non_finite",
    "invalid_molecule",
)


def _definition(identifier, value, calls, *, availability=AvailabilityStatus.AVAILABLE):
    def calculator(molecule):
        calls[identifier] += 1
        return value

    charge = identifier in CHARGE_IDS
    bcut = identifier in BCUT_IDS
    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider="rdkit" if charge or bcut else "fixture",
        calculator=calculator,
        family="partial_charge" if charge else "bcut" if bcut else "test",
        definition="Controlled report descriptor fixture",
        source="tests.test_descriptor_diagnostics_report",
        unit_or_convention="test",
        dimensionality=(
            Dimensionality.UNKNOWN if bcut else Dimensionality.ONE_D_TWO_D
        ),
        provider_version="2026.03.2" if charge or bcut else "test-1",
        requirements=(
            ("molecule", "coordinate_requirements_unreviewed")
            if bcut
            else ("molecule_2d",)
        ),
        parameter_names=(),
        support_status=SupportStatus.CANDIDATE if bcut else SupportStatus.SUPPORTED,
        availability=availability,
        implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
        scientific_status=(
            ScientificStatus.NOT_REVIEWED if bcut else ScientificStatus.PROPOSED
        ),
        implementation_reference=(
            f"rdkit.Chem.Descriptors.descList:{identifier}"
            if charge
            else (
                "rdkit.Chem.Descriptors.descList:"
                f"{identifier} -> rdkit.Chem.ChemUtils.DescriptorUtilities:{identifier}"
                if bcut
                else f"tests:{identifier}"
            )
        ),
    )


def _synthetic_engine(
    identifiers=(CHARGE_ID, BCUT_ID, OTHER_ID),
    *,
    unavailable=(),
):
    scalar_calls = Counter()
    values = {CHARGE_ID: 1.25, BCUT_ID: float("nan"), OTHER_ID: 7.0}
    definitions = tuple(
        _definition(
            identifier,
            values.get(identifier, 3.0),
            scalar_calls,
            availability=(
                AvailabilityStatus.UNAVAILABLE
                if identifier in unavailable
                else AvailabilityStatus.AVAILABLE
            ),
        )
        for identifier in identifiers
    )
    profile = make_custom_profile(
        identifiers,
        identifier="synthetic-public-diagnostic-report",
        status=ProfileStatus.PROPOSED,
        selection_rationale="Controlled partial selection for report tests.",
    )
    return DescriptorEngine(DescriptorCatalog(definitions)), profile, scalar_calls


def _install_controlled_rules(monkeypatch):
    probe_calls = Counter()
    monkeypatch.setattr(
        diagnostics,
        "_verify_partial_charge_provider",
        lambda: ({identifier: object() for identifier in CHARGE_IDS}, None),
    )
    monkeypatch.setattr(
        diagnostics, "_verify_resolved_member", lambda item, registry: None
    )
    monkeypatch.setattr(
        diagnostics,
        "_verify_bcut_provider",
        lambda: ({identifier: object() for identifier in BCUT_IDS}, None),
    )
    monkeypatch.setattr(diagnostics, "_verify_bcut_member", lambda item, registry: None)

    def charge_probe(
        molecule,
        *,
        probe_id,
        molecule_position,
        molecule_id,
    ):
        probe_calls["charge"] += 1
        return SharedChargeProbe(
            probe_id=probe_id,
            molecule_position=molecule_position,
            molecule_id=molecule_id,
            policy="controlled non-finite charge observation",
            observations=(ProbeObservation(0, 11, ProbeObservationKind.NAN),),
            replay_values=tuple(
                ReplayValue(identifier, ProbeObservationKind.FINITE, 1.25)
                for identifier in CHARGE_IDS
            ),
        )

    def bcut_probe(
        molecule,
        *,
        probe_id,
        molecule_position,
        molecule_id,
        selected_member_references,
    ):
        probe_calls["bcut"] += 1
        return SharedBCUTProbe(
            probe_id=probe_id,
            molecule_position=molecule_position,
            molecule_id=molecule_id,
            policy="controlled BCUT exception evidence",
            selected_member_references=selected_member_references,
            vector_error_type="ValueError",
            vector_error_message=MISSING_NA,
            explicit_element="Na",
            contrast_attempted=True,
            contrast_error_type="ValueError",
            contrast_error_message=MISSING_NA,
            contrast_element="Na",
        )

    monkeypatch.setattr(diagnostics, "_probe_partial_charges", charge_probe)
    monkeypatch.setattr(diagnostics, "_probe_bcut_vector", bcut_probe)
    return probe_calls


def _run_public_report(monkeypatch, molecules, identifiers=(CHARGE_ID, BCUT_ID, OTHER_ID), *, unavailable=()):
    engine, profile, scalar_calls = _synthetic_engine(
        identifiers,
        unavailable=unavailable,
    )
    probe_calls = _install_controlled_rules(monkeypatch)
    batch_calls = Counter()
    original_calculate_batch = engine.calculate_batch

    def counted_batch(*args, **kwargs):
        batch_calls["batch"] += 1
        return original_calculate_batch(*args, **kwargs)

    monkeypatch.setattr(engine, "calculate_batch", counted_batch)
    report = analyze_descriptor_diagnostics(engine, molecules, profile)
    return report, scalar_calls, probe_calls, batch_calls


def _canonical_sha256(document):
    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_public_api_uses_one_mixed_batch_and_preserves_original_identity(monkeypatch):
    assert public_descriptors.DescriptorDiagnosticReport is DescriptorDiagnosticReport
    assert public_descriptors.analyze_descriptor_diagnostics is analyze_descriptor_diagnostics
    assert "DescriptorDiagnosticReport" in public_descriptors.__all__
    assert "analyze_descriptor_diagnostics" in public_descriptors.__all__

    report, scalar_calls, probe_calls, batch_calls = _run_public_report(
        monkeypatch,
        (MoleculeInput("mol-1", "CCO"),),
    )

    assert isinstance(report, DescriptorDiagnosticReport)
    assert batch_calls == {"batch": 1}
    assert scalar_calls == {CHARGE_ID: 1, BCUT_ID: 1, OTHER_ID: 1}
    assert probe_calls == {"charge": 1, "bcut": 1}
    original_cells = tuple(
        cell for molecule in report.batch.molecules for cell in molecule.descriptors
    )
    assert all(
        evidence.descriptor_result is cell
        for evidence, cell in zip(report.cell_evidence, original_cells)
    )
    assert [probe.probe_id for probe in report.charge_probes] == [
        "D06-CHG-01:probe:0"
    ]
    assert [probe.probe_id for probe in report.bcut_probes] == [
        "D06-BCUT-01:probe:0"
    ]


def test_report_reconciles_complete_coverage_findings_and_probe_references(monkeypatch):
    report, _, _, _ = _run_public_report(
        monkeypatch,
        (MoleculeInput("mol-1", "CCO"),),
    )
    document = report.to_dict()
    coverage = document["coverage"]

    assert document["schema_version"] == "1.0"
    assert document["artifact_id"] == "descriptor_diagnostic_report"
    assert document["ruleset_version"] == "1.0"
    assert document["engine_result"]["schema_version"] == "1.2"
    assert coverage["selected_descriptor_ids"] == [CHARGE_ID, BCUT_ID, OTHER_ID]
    assert coverage["selected_descriptor_count"] == 3
    assert coverage["molecule_count"] == 1
    assert coverage["cell_count"] == 3
    assert coverage["cell_status_counts"] == {
        status: 2 if status == "calculated" else 1 if status == "non_finite" else 0
        for status in CELL_STATUSES
    }
    assert coverage["invoked_cell_count"] == 3
    assert coverage["noninvoked_cell_count"] == 0
    assert coverage["cells_with_registered_rule_evaluations"] == 2
    assert coverage["cells_without_registered_rule_evaluations"] == 1
    assert coverage["evaluated_cell_count"] == 2
    assert coverage["cells_with_only_not_evaluated_records"] == 0
    assert coverage["recorded_rule_evaluation_count"] == 2
    assert coverage["rule_evidence_status_counts"] == {
        "D06-CHG-01": {
            status: 1 if status == "confirmed" else 0 for status in EVIDENCE_STATUSES
        },
        "D06-BCUT-01": {
            status: 1 if status == "confirmed" else 0 for status in EVIDENCE_STATUSES
        },
    }

    findings = document["findings"]
    assert findings["rule_count"] == 2
    assert findings["finding_count"] == 2
    assert findings["distinct_affected_cell_count"] == 2
    assert findings["distinct_affected_descriptor_count"] == 2
    assert findings["affected_descriptor_ids"] == [CHARGE_ID, BCUT_ID]
    assert [item["cell_evidence_index"] for item in findings["items"]] == [0, 1]
    assert [item["rule_id"] for item in findings["items"]] == [
        "D06-CHG-01",
        "D06-BCUT-01",
    ]
    assert document["charge_probes"][0]["observations"] == [
        {
            "atom_position": 0,
            "atomic_number": 11,
            "kind": "nan",
            "value": None,
            "error_detail": None,
        }
    ]
    assert document["cell_evidence"][0]["rule_evaluations"][0][
        "shared_probe_id"
    ] == document["charge_probes"][0]["probe_id"]
    assert document["cell_evidence"][1]["rule_evaluations"][0][
        "shared_probe_id"
    ] == document["bcut_probes"][0]["probe_id"]


def test_serialization_is_deterministic_strict_and_preserves_engine_provenance(monkeypatch):
    report, _, _, _ = _run_public_report(
        monkeypatch,
        (MoleculeInput("mol-1", "CCO"),),
    )
    first = report.to_dict()
    second = report.to_dict()
    content = dict(first)
    content_hash = content.pop("canonical_content_sha256")

    assert first == second
    assert first is not second
    assert content_hash == _canonical_sha256(content)
    assert report.canonical_content_sha256 == content_hash
    assert report.canonical_json() == json.dumps(
        first,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    assert json.loads(report.canonical_json()) == first
    assert first["engine_result"] == report.batch.to_dict()
    assert first["engine_result_canonical_sha256"] == report.batch.canonical_sha256
    assert first["provenance"]["execution_context_sha256"] == first[
        "engine_result"
    ]["execution_context_sha256"]
    assert first["provenance"]["catalog"] == first["engine_result"]["catalog"]
    assert first["provenance"]["profile"] == first["engine_result"]["profile"]
    assert set(first["environment"]["platform"]) == {"system", "architecture"}
    assert [rule["rule_id"] for rule in first["registered_rules"]] == [
        "D06-CHG-01",
        "D06-BCUT-01",
    ]
    assert [len(rule["expected_source_hash_references"]) for rule in first["registered_rules"]] == [5, 2]
    assert all(
        reference["binary_identity_proof"] is False
        for rule in first["registered_rules"]
        for reference in rule["expected_source_hash_references"]
    )

    first["coverage"]["cell_count"] = -1
    assert report.to_dict()["coverage"]["cell_count"] == 3


def test_serialization_never_recalculates_probes_or_writes(monkeypatch):
    report, scalar_calls, probe_calls, batch_calls = _run_public_report(
        monkeypatch,
        (MoleculeInput("mol-1", "CCO"),),
    )
    expected_counts = (scalar_calls.copy(), probe_calls.copy(), batch_calls.copy())
    original_open = builtins.open
    write_attempts = []

    def guarded_open(*args, **kwargs):
        mode = kwargs.get("mode", args[1] if len(args) > 1 else "r")
        if any(flag in mode for flag in "wax+"):
            write_attempts.append((args, kwargs))
            raise AssertionError("serialization attempted a filesystem write")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(
        diagnostics,
        "_probe_partial_charges",
        lambda *args, **kwargs: pytest.fail("charge probe reran during serialization"),
    )
    monkeypatch.setattr(
        diagnostics,
        "_probe_bcut_vector",
        lambda *args, **kwargs: pytest.fail("BCUT probe reran during serialization"),
    )

    report.to_dict()
    report.canonical_json()
    _ = report.canonical_content_sha256

    assert write_attempts == []
    assert (scalar_calls, probe_calls, batch_calls) == expected_counts


def test_strict_serialization_rejects_nonstandard_numbers(monkeypatch):
    report, _, _, _ = _run_public_report(
        monkeypatch,
        (MoleculeInput("mol-1", "CCO"),),
    )

    class _NonstandardProbe:
        def to_dict(self):
            return {"nonstandard": float("nan")}

    invalid_report = replace(report, charge_probes=(_NonstandardProbe(),))
    with pytest.raises(ValueError, match="Out of range float values"):
        invalid_report.to_dict()
    with pytest.raises(ValueError, match="Out of range float values"):
        invalid_report.canonical_json()


def test_empty_and_no_rule_reports_are_explicit_without_extra_probes(monkeypatch):
    empty, empty_scalars, empty_probes, empty_batches = _run_public_report(
        monkeypatch,
        (),
    )
    empty_document = empty.to_dict()
    assert empty_batches == {"batch": 1}
    assert empty_scalars == empty_probes == {}
    assert empty_document["coverage"]["molecule_count"] == 0
    assert empty_document["coverage"]["cell_count"] == 0
    assert empty_document["findings"]["finding_count"] == 0
    assert any(
        "Empty input" in limitation for limitation in empty_document["limitations"]
    )

    no_rule, no_rule_scalars, no_rule_probes, no_rule_batches = _run_public_report(
        monkeypatch,
        (MoleculeInput("mol-1", "CCO"),),
        identifiers=(OTHER_ID,),
    )
    no_rule_document = no_rule.to_dict()
    assert no_rule_batches == {"batch": 1}
    assert no_rule_scalars == {OTHER_ID: 1}
    assert no_rule_probes == {}
    assert no_rule_document["coverage"]["cells_with_registered_rule_evaluations"] == 0
    assert no_rule_document["coverage"]["cells_without_registered_rule_evaluations"] == 1
    assert no_rule_document["findings"]["finding_count"] == 0
    assert all(
        all(count == 0 for count in rule_counts.values())
        for rule_counts in no_rule_document["coverage"][
            "rule_evidence_status_counts"
        ].values()
    )


@pytest.mark.parametrize(
    ("molecule", "unavailable", "expected_invoked"),
    [
        (MoleculeInput("invalid", "C1"), (), 0),
        (MoleculeInput("noninvoked", "CCO"), (CHARGE_ID, BCUT_ID), 1),
    ],
)
def test_invalid_and_noninvoked_reports_count_records_as_not_evaluated(
    monkeypatch,
    molecule,
    unavailable,
    expected_invoked,
):
    report, _, probe_calls, batch_calls = _run_public_report(
        monkeypatch,
        (molecule,),
        unavailable=unavailable,
    )
    document = report.to_dict()
    coverage = document["coverage"]

    assert batch_calls == {"batch": 1}
    assert probe_calls == {}
    assert coverage["invoked_cell_count"] == expected_invoked
    assert coverage["noninvoked_cell_count"] == 3 - expected_invoked
    assert coverage["cells_with_registered_rule_evaluations"] == 2
    assert coverage["evaluated_cell_count"] == 0
    assert coverage["cells_with_only_not_evaluated_records"] == 2
    assert coverage["rule_evidence_status_counts"]["D06-CHG-01"][
        "not_evaluated"
    ] == 1
    assert coverage["rule_evidence_status_counts"]["D06-BCUT-01"][
        "not_evaluated"
    ] == 1
    assert document["findings"]["finding_count"] == 0
