# SPDX-License-Identifier: LGPL-3.0-or-later

"""Focused evidence for D06-CHG-01 revision 1."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest
from rdkit import rdBase
from rdkit.Chem import Descriptors

import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics
from hddflyzer.chem.descriptors import (
    AvailabilityStatus,
    DescriptorCatalog,
    DescriptorDefinition,
    DescriptorEngine,
    DescriptorReason,
    DescriptorResultStatus,
    Dimensionality,
    ImplementationStatus,
    MoleculeInput,
    ProfileStatus,
    ScientificStatus,
    SupportStatus,
    build_full_catalog,
    make_custom_profile,
)
from hddflyzer.chem.descriptors.descriptor_diagnostics import (
    EvidenceStatus,
    PARTIAL_CHARGE_RULE,
    ProbeObservation,
    ProbeObservationKind,
    ReplayValue,
    SharedChargeProbe,
    diagnose_partial_charge_descriptors,
)
from hddflyzer.chem.descriptors.engine import (
    BatchResult,
    DescriptorResult,
    ExecutionMode,
)


TARGET_IDS = (
    "MinPartialCharge",
    "MaxPartialCharge",
    "MinAbsPartialCharge",
    "MaxAbsPartialCharge",
)


@dataclass(frozen=True)
class _ParameterEvidence:
    required_extra_parameters: tuple[str, ...] = ()

    def to_execution_dict(self, registered_parameter_names):
        return {
            "introspection_status": "synthetic",
            "contract_status": "synthetic_fixture",
            "registered_parameter_names": list(registered_parameter_names),
        }


def _result(
    descriptor_id="MinPartialCharge",
    *,
    value=1.0,
    status=DescriptorResultStatus.CALCULATED,
):
    return DescriptorResult(
        descriptor_id=descriptor_id,
        output_name=descriptor_id,
        provider="rdkit",
        provider_version="2026.03.2",
        definition_version="1",
        implementation_reference=f"rdkit.Chem.Descriptors.descList:{descriptor_id}",
        parameters=(),
        provider_parameter_evidence=_ParameterEvidence(),
        registered_parameter_names=(),
        availability="available",
        support_status="supported",
        implementation_status="structurally_verified",
        scientific_status="proposed",
        metadata_pending=(),
        status=status,
        reason=(
            DescriptorReason.CALCULATED
            if status is DescriptorResultStatus.CALCULATED
            else DescriptorReason.RESULT_NON_FINITE
        ),
        value=value,
        invocation_attempted=True,
        invocation_mode=ExecutionMode.DIAGNOSTIC,
        diagnostic_execution=True,
    )


def _definition(identifier, value=1.0, *, availability=AvailabilityStatus.AVAILABLE):
    def calculator(molecule):
        return value

    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider="rdkit" if identifier in TARGET_IDS else "fixture",
        calculator=calculator,
        family="test",
        definition="Synthetic scalar descriptor",
        source="tests.test_descriptor_diagnostics_charge",
        unit_or_convention="test",
        dimensionality=Dimensionality.ONE_D_TWO_D,
        provider_version="2026.03.2" if identifier in TARGET_IDS else "test-1",
        requirements=("molecule_2d",),
        parameter_names=(),
        support_status=SupportStatus.SUPPORTED,
        availability=availability,
        implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
        scientific_status=ScientificStatus.PROPOSED,
        implementation_reference=(
            f"rdkit.Chem.Descriptors.descList:{identifier}"
            if identifier in TARGET_IDS
            else f"tests:{identifier}"
        ),
    )


def _synthetic_engine(*identifiers, availability=AvailabilityStatus.AVAILABLE):
    definitions = tuple(
        _definition(
            identifier,
            availability=availability if identifier in TARGET_IDS else AvailabilityStatus.AVAILABLE,
        )
        for identifier in identifiers
    )
    profile = make_custom_profile(
        identifiers,
        identifier="synthetic-charge-evidence",
        status=ProfileStatus.PROPOSED,
    )
    return DescriptorEngine(DescriptorCatalog(definitions)), profile


def _replay(value=1.0, *, nonfinite_id=None, nonfinite_kind=ProbeObservationKind.NAN):
    return tuple(
        ReplayValue(
            descriptor_id,
            nonfinite_kind if descriptor_id == nonfinite_id else ProbeObservationKind.FINITE,
            None if descriptor_id == nonfinite_id else value,
        )
        for descriptor_id in TARGET_IDS
    )


def _finite_probe(
    probe_id="probe-1", molecule_position=0, molecule_id="mol-1", value=1.0
):
    return SharedChargeProbe(
        probe_id,
        molecule_position,
        molecule_id,
        "synthetic ordinary-call policy",
        (ProbeObservation(0, 6, ProbeObservationKind.FINITE, value),),
        _replay(value),
    )


def _accept_synthetic_members(monkeypatch, probe_factory=_finite_probe):
    monkeypatch.setattr(
        diagnostics,
        "_verify_partial_charge_provider",
        lambda: ({descriptor_id: object() for descriptor_id in TARGET_IDS}, None),
    )
    monkeypatch.setattr(
        diagnostics, "_verify_resolved_member", lambda item, registry: None
    )
    monkeypatch.setattr(diagnostics, "_probe_partial_charges", probe_factory)


def test_rule_registration_has_exact_accredited_identity_and_configuration():
    assert PARTIAL_CHARGE_RULE.rule_id == "D06-CHG-01"
    assert PARTIAL_CHARGE_RULE.revision == "1"
    assert PARTIAL_CHARGE_RULE.descriptor_ids == TARGET_IDS
    assert PARTIAL_CHARGE_RULE.provider == "rdkit"
    assert PARTIAL_CHARGE_RULE.provider_version == "2026.03.2"
    assert PARTIAL_CHARGE_RULE.implementation_references == tuple(
        f"rdkit.Chem.Descriptors.descList:{descriptor_id}"
        for descriptor_id in TARGET_IDS
    )
    assert "no registered parameters or parameter overrides" in (
        PARTIAL_CHARGE_RULE.required_configuration
    )


@pytest.mark.skipif(
    rdBase.rdkitVersion != "2026.03.2",
    reason="Provider-specific evidence requires RDKit 2026.03.2",
)
def test_actual_target_batch_reproduces_order_sensitive_charge_evidence():
    profile = make_custom_profile(
        TARGET_IDS,
        identifier="actual-charge-diagnostic",
        status=ProfileStatus.PROPOSED,
    )
    inputs = (
        MoleculeInput("ethanol", "CCO"),
        MoleculeInput("iron", "C[Fe]C"),
        MoleculeInput("iron_first", "C[Fe]C.CCO"),
        MoleculeInput("ethanol_first", "CCO.C[Fe]C"),
    )

    batch, evidence, probes = diagnose_partial_charge_descriptors(
        DescriptorEngine(build_full_catalog()), inputs, profile
    )

    assert batch.cell_count == 16
    assert sum(
        cell.invocation_attempted
        for molecule in batch.molecules
        for cell in molecule.descriptors
    ) == 16
    assert len(probes) == 4
    assert [probe.molecule_id for probe in probes] == [item.identifier for item in inputs]
    assert [[item.kind for item in probe.observations] for probe in probes] == [
        [ProbeObservationKind.FINITE] * 3,
        [ProbeObservationKind.NAN] * 3,
        [ProbeObservationKind.NAN] * 3 + [ProbeObservationKind.FINITE] * 3,
        [ProbeObservationKind.FINITE] * 3 + [ProbeObservationKind.NAN] * 3,
    ]
    assert [molecule.status_counts for molecule in batch.molecules] == [
        {"calculated": 4, "not_applicable": 0, "unavailable": 0, "calculation_error": 0, "non_finite": 0, "invalid_molecule": 0},
        {"calculated": 0, "not_applicable": 0, "unavailable": 0, "calculation_error": 0, "non_finite": 4, "invalid_molecule": 0},
        {"calculated": 4, "not_applicable": 0, "unavailable": 0, "calculation_error": 0, "non_finite": 0, "invalid_molecule": 0},
        {"calculated": 0, "not_applicable": 0, "unavailable": 0, "calculation_error": 0, "non_finite": 4, "invalid_molecule": 0},
    ]
    statuses = [
        {item.rule_evaluations[0].evidence_status for item in evidence[index:index + 4]}
        for index in range(0, 16, 4)
    ]
    assert statuses == [
        {EvidenceStatus.NOT_TRIGGERED},
        {EvidenceStatus.CONFIRMED},
        {EvidenceStatus.CONFIRMED},
        {EvidenceStatus.CONFIRMED},
    ]
    assert {
        item.rule_evaluations[0].category for item in evidence[8:12]
    } == {"finite_result_with_nonfinite_intermediates"}
    assert {
        item.rule_evaluations[0].category for item in evidence[4:8] + evidence[12:16]
    } == {"nonfinite_result_with_nonfinite_intermediates"}

    replay_by_probe = [
        {item.descriptor_id: item for item in probe.replay_values} for probe in probes
    ]
    for molecule_position in (0, 2):
        for cell in batch.molecules[molecule_position].descriptors:
            replay = replay_by_probe[molecule_position][cell.descriptor_id]
            assert replay.kind is ProbeObservationKind.FINITE
            assert cell.value == replay.value
    ethanol_values = {cell.descriptor_id: cell.value for cell in batch.molecules[0].descriptors}
    iron_first_values = {cell.descriptor_id: cell.value for cell in batch.molecules[2].descriptors}
    assert ethanol_values.keys() == iron_first_values.keys() == set(TARGET_IDS)
    assert ethanol_values == iron_first_values
    assert batch.molecules[2].canonical_isomeric_smiles == (
        batch.molecules[3].canonical_isomeric_smiles
    )
    assert all(
        item.descriptor_result is batch.molecules[item.molecule_position].descriptors[
            item.descriptor_position
        ]
        for item in evidence
    )
    assert all(item.engine_batch_sha256 == batch.canonical_sha256 for item in evidence)
    assert all(item.descriptor_result.scientific_status == "proposed" for item in evidence)
    assert all(
        item.descriptor_result.implementation_status == "structurally_verified"
        for item in evidence
    )
    for item in (*evidence, *probes):
        json.dumps(item.to_dict(), allow_nan=False)


def test_subset_mixed_profile_leaves_nonmember_uncovered(monkeypatch):
    calls = []

    def fake_probe(molecule, **identity):
        calls.append(identity)
        return _finite_probe(**identity)

    _accept_synthetic_members(monkeypatch, fake_probe)
    engine, profile = _synthetic_engine("MinPartialCharge", "other_scalar")
    batch, evidence, probes = diagnose_partial_charge_descriptors(
        engine, (MoleculeInput("mol", "CCO"),), profile
    )

    assert len(probes) == 1
    assert len(calls) == 1
    assert evidence[0].rule_evaluations[0].evidence_status is EvidenceStatus.NOT_TRIGGERED
    assert evidence[1].descriptor_result.descriptor_id == "other_scalar"
    assert evidence[1].rule_evaluations == ()
    assert batch.molecules[0].descriptors == tuple(item.descriptor_result for item in evidence)


def test_duplicate_structures_with_distinct_ids_never_share_probe(monkeypatch):
    calls = []
    hash_calls = []
    original_hash = BatchResult.canonical_sha256.fget

    def counted_hash(batch):
        hash_calls.append(batch)
        return original_hash(batch)

    monkeypatch.setattr(BatchResult, "canonical_sha256", property(counted_hash))

    def fake_probe(molecule, **identity):
        calls.append(identity)
        return _finite_probe(**identity)

    _accept_synthetic_members(monkeypatch, fake_probe)
    engine, profile = _synthetic_engine("MinPartialCharge")
    batch, evidence, probes = diagnose_partial_charge_descriptors(
        engine,
        (MoleculeInput("first", "CCO"), MoleculeInput("second", "CCO")),
        profile,
    )

    assert [probe.probe_id for probe in probes] == [
        "D06-CHG-01:probe:0",
        "D06-CHG-01:probe:1",
    ]
    assert [probe.molecule_id for probe in probes] == ["first", "second"]
    assert [item.rule_evaluations[0].shared_probe_id for item in evidence] == [
        probes[0].probe_id,
        probes[1].probe_id,
    ]
    assert len(calls) == 2
    assert len(hash_calls) == 1 and hash_calls[0] is batch
    expected_hash = original_hash(batch)
    assert all(item.engine_batch_sha256 == expected_hash for item in evidence)


def test_empty_invalid_and_noninvoked_batches_create_no_probe(monkeypatch):
    def forbidden_probe(*args, **kwargs):
        raise AssertionError("probe must not run")

    _accept_synthetic_members(monkeypatch, forbidden_probe)
    engine, profile = _synthetic_engine(
        "MinPartialCharge", availability=AvailabilityStatus.UNAVAILABLE
    )

    empty = diagnose_partial_charge_descriptors(engine, (), profile)
    invalid = diagnose_partial_charge_descriptors(
        engine, (MoleculeInput("invalid", "C1CC"),), profile
    )
    noninvoked = diagnose_partial_charge_descriptors(
        engine, (MoleculeInput("valid", "CCO"),), profile
    )

    assert empty[1:] == ((), ())
    assert invalid[2] == ()
    assert noninvoked[2] == ()
    assert invalid[1][0].rule_evaluations[0].evidence_status is EvidenceStatus.NOT_EVALUATED
    assert noninvoked[1][0].rule_evaluations[0].evidence_status is EvidenceStatus.NOT_EVALUATED


def test_reparse_metadata_mismatch_is_unresolved_without_probe(monkeypatch):
    _accept_synthetic_members(
        monkeypatch,
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no probe")),
    )
    monkeypatch.setattr(
        diagnostics,
        "_metadata_mismatch",
        lambda parsed, result: "synthetic canonical metadata mismatch",
    )
    engine, profile = _synthetic_engine("MinPartialCharge")

    _, evidence, probes = diagnose_partial_charge_descriptors(
        engine, (MoleculeInput("mol", "CCO"),), profile
    )

    assert probes == ()
    assert evidence[0].rule_evaluations[0].evidence_status is EvidenceStatus.UNRESOLVED
    assert "metadata mismatch" in evidence[0].rule_evaluations[0].reason


@pytest.mark.parametrize(
    "failure",
    [
        "Unaccredited RDKit version",
        "Unverified parameter overrides",
        "Source SHA-256 differs",
        "Resolved callable is substituted",
        "Registry callable is ambiguous",
    ],
)
def test_unaccredited_configuration_records_no_probe(monkeypatch, failure):
    monkeypatch.setattr(
        diagnostics, "_verify_partial_charge_provider", lambda: (None, failure)
    )
    monkeypatch.setattr(
        diagnostics,
        "_probe_partial_charges",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no probe")),
    )
    engine, profile = _synthetic_engine("MinPartialCharge")

    _, evidence, probes = diagnose_partial_charge_descriptors(
        engine, (MoleculeInput("mol", "CCO"),), profile
    )

    assert probes == ()
    evaluation = evidence[0].rule_evaluations[0]
    assert evaluation.evidence_status is EvidenceStatus.NOT_EVALUATED
    assert evaluation.reason == failure


def test_provider_accreditation_rejects_version_source_substitution_and_ambiguity(
    monkeypatch,
):
    # Exercise the real verifier on a controlled synthetic provider. Changing
    # only rdkitVersion on a newer installed wheel is not a provider fixture.
    def forbidden_charge(mol, nIter=12, throwOnParamFailure=False):
        """nIter=12, throwOnParamFailure=False"""
        raise AssertionError("No provider call is allowed in this test")

    charge_module = SimpleNamespace(ComputeGasteigerCharges=forbidden_charge)

    def aggregate(mol, force=False):
        raise AssertionError("No aggregate call is allowed in this test")

    def minimum(mol, force=False):
        raise AssertionError("No wrapper call is allowed in this test")

    def maximum(mol, force=False):
        raise AssertionError("No wrapper call is allowed in this test")

    def minimum_abs(mol, force=False):
        raise AssertionError("No wrapper call is allowed in this test")

    def maximum_abs(mol, force=False):
        raise AssertionError("No wrapper call is allowed in this test")

    wrappers = dict(zip(TARGET_IDS, (minimum, maximum, minimum_abs, maximum_abs)))
    provider = SimpleNamespace(_ChargeDescriptors=aggregate, **wrappers)
    # The verifier inspects __globals__ bindings, rather than executing these
    # functions. monkeypatch restores the test module's globals on exit.
    monkeypatch.setitem(aggregate.__globals__, "rdPartialCharges", charge_module)
    monkeypatch.setitem(aggregate.__globals__, "_ChargeDescriptors", aggregate)
    monkeypatch.setattr(diagnostics, "Descriptors", provider)
    monkeypatch.setattr(diagnostics, "rdPartialCharges", charge_module)
    monkeypatch.setattr(
        diagnostics, "build_safe_rdkit_registry", lambda: (wrappers, {})
    )
    synthetic_hashes = {
        name: diagnostics._source_sha256(fn)
        for name, fn in {"_ChargeDescriptors": aggregate, **wrappers}.items()
    }
    monkeypatch.setattr(diagnostics, "_CHARGE_SOURCE_SHA256", synthetic_hashes)
    monkeypatch.setattr(diagnostics.rdBase, "rdkitVersion", "2026.03.2")
    # A positive control must reach the end of the verifier before injecting
    # any fault. This is not accreditation of the installed RDKit provider.
    assert diagnostics._verify_partial_charge_provider() == (wrappers, None)

    with monkeypatch.context() as fault:
        fault.setattr(diagnostics.rdBase, "rdkitVersion", "2099.01.1")
        registry, reason = diagnostics._verify_partial_charge_provider()
        assert registry is None
        assert "not accredited" in reason

    with monkeypatch.context() as fault:
        fault.setattr(diagnostics, "_source_sha256", lambda value: "0" * 64)
        registry, reason = diagnostics._verify_partial_charge_provider()
        assert registry is None
        assert reason == "Source SHA-256 differs for _ChargeDescriptors"

    with monkeypatch.context() as fault:
        substituted = dict(wrappers)
        substituted["MinPartialCharge"] = object()
        fault.setattr(
            diagnostics, "build_safe_rdkit_registry", lambda: (substituted, {})
        )
        registry, reason = diagnostics._verify_partial_charge_provider()
        assert registry is None
        assert "callable identity" in reason

    with monkeypatch.context() as fault:
        fault.setattr(
            diagnostics,
            "build_safe_rdkit_registry",
            lambda: (wrappers, {"MinPartialCharge": "duplicate registry entries"}),
        )
        registry, reason = diagnostics._verify_partial_charge_provider()
        assert registry is None
        assert "ambiguous" in reason

    with monkeypatch.context() as fault:
        fault.setitem(aggregate.__globals__, "rdPartialCharges", SimpleNamespace())
        registry, reason = diagnostics._verify_partial_charge_provider()
        assert registry is None
        assert reason == "Aggregate Gasteiger binding differs from the accredited provider"

    assert diagnostics._verify_partial_charge_provider() == (wrappers, None)


def test_resolved_member_rejects_parameters_and_substituted_callable():
    wrapper = Descriptors.MinPartialCharge
    definition = SimpleNamespace(
        identifier="MinPartialCharge",
        output_name="MinPartialCharge",
        provider="rdkit",
        provider_version="2026.03.2",
        definition_version="1",
        implementation_reference="rdkit.Chem.Descriptors.descList:MinPartialCharge",
        parameter_names=("force",),
        calculator=wrapper,
    )
    item = SimpleNamespace(definition=definition, parameters=())
    assert "registered parameters" in diagnostics._verify_resolved_member(
        item, {"MinPartialCharge": wrapper}
    )

    definition.parameter_names = ()
    item.parameters = (("force", True),)
    assert "parameter overrides" in diagnostics._verify_resolved_member(
        item, {"MinPartialCharge": wrapper}
    )

    item.parameters = ()
    definition.calculator = lambda molecule: 1.0
    assert "callable identity" in diagnostics._verify_resolved_member(
        item, {"MinPartialCharge": wrapper}
    )


def test_missing_and_error_probes_are_unresolved_and_json_safe():
    missing = SharedChargeProbe(
        "missing",
        0,
        "mol",
        "synthetic",
        (ProbeObservation(0, 6, ProbeObservationKind.MISSING),),
        error="Probe did not produce a numeric charge for every atom",
    )
    error = SharedChargeProbe(
        "error",
        0,
        "mol",
        "synthetic",
        (
            ProbeObservation(
                0,
                6,
                ProbeObservationKind.ERROR,
                error_detail="ValueError: synthetic",
            ),
        ),
        error="ValueError: synthetic",
    )

    for probe in (missing, error):
        evaluation = diagnostics._evaluate_charge_cell(_result(), probe)
        assert evaluation.evidence_status is EvidenceStatus.UNRESOLVED
        json.dumps(probe.to_dict(), allow_nan=False)


def test_infinity_replay_confirms_nonfinite_without_raw_infinity():
    replay = _replay(nonfinite_id="MinPartialCharge", nonfinite_kind=ProbeObservationKind.POSITIVE_INFINITY)
    probe = SharedChargeProbe(
        "infinity",
        0,
        "mol",
        "synthetic",
        (ProbeObservation(0, 6, ProbeObservationKind.POSITIVE_INFINITY),),
        replay,
    )
    cell = _result(value=None, status=DescriptorResultStatus.NON_FINITE)

    evaluation = diagnostics._evaluate_charge_cell(cell, probe)

    assert evaluation.evidence_status is EvidenceStatus.CONFIRMED
    assert evaluation.category == "nonfinite_result_with_nonfinite_intermediates"
    assert replay[0].value is None
    json.dumps(probe.to_dict(), allow_nan=False)


def test_scalar_mismatch_is_unresolved_without_tolerance_or_replacement():
    evaluation = diagnostics._evaluate_charge_cell(
        _result(value=2.0), _finite_probe(value=1.0)
    )

    assert evaluation.evidence_status is EvidenceStatus.UNRESOLVED
    assert evaluation.category == "scalar_replay_mismatch"


def test_finite_magnitude_alone_does_not_trigger_rule():
    magnitude = 1.0e300
    evaluation = diagnostics._evaluate_charge_cell(
        _result(value=magnitude), _finite_probe(value=magnitude)
    )

    assert evaluation.evidence_status is EvidenceStatus.NOT_TRIGGERED
    assert evaluation.category == "complete_finite_vector"
