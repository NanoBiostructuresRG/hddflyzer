# SPDX-License-Identifier: LGPL-3.0-or-later

"""Focused evidence for D06-BCUT-01 revision 1."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

import hddflyzer.chem.descriptors.descriptor_diagnostics as diagnostics
from hddflyzer.chem.descriptors import (
    AvailabilityStatus,
    DescriptorCatalog,
    DescriptorDefinition,
    DescriptorEngine,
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
    BCUT_RULE,
    BCUTVectorComponent,
    EvidenceStatus,
    ProbeObservationKind,
    SharedBCUTProbe,
    diagnose_bcut_descriptors,
)


TARGET_IDS = (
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
ETHANOL_REFERENCE = (
    16.248991329327914,
    10.908168035086371,
    1.3402935186707783,
    -1.52235869276019,
    1.2962426382141046,
    -1.5683635470355741,
    3.835802335589486,
    0.3184056131739115,
)
ACETATE_REFERENCE = (
    16.36392906806316,
    10.854985217204096,
    1.459606749757402,
    -1.7666675953305462,
    1.306448665688008,
    -2.1593595007933417,
    5.598257658193885,
    -0.30171022802025677,
)


def _definition(
    identifier,
    value,
    *,
    availability=AvailabilityStatus.AVAILABLE,
):
    def calculator(molecule):
        return value

    target = identifier in TARGET_IDS
    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider="rdkit" if target else "fixture",
        calculator=calculator,
        family="bcut" if target else "test",
        definition="Synthetic descriptor fixture",
        source="tests.test_descriptor_diagnostics_bcut",
        unit_or_convention="test",
        dimensionality=Dimensionality.UNKNOWN if target else Dimensionality.ONE_D_TWO_D,
        provider_version="2026.03.2" if target else "test-1",
        requirements=(
            ("molecule", "coordinate_requirements_unreviewed")
            if target
            else ("molecule_2d",)
        ),
        parameter_names=(),
        support_status=SupportStatus.CANDIDATE if target else SupportStatus.SUPPORTED,
        availability=availability,
        implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
        scientific_status=ScientificStatus.NOT_REVIEWED,
        implementation_reference=(
            "rdkit.Chem.Descriptors.descList:"
            f"{identifier} -> rdkit.Chem.ChemUtils.DescriptorUtilities:{identifier}"
            if target
            else f"tests:{identifier}"
        ),
    )


def _synthetic_engine(
    identifiers,
    *,
    values=None,
    availability=AvailabilityStatus.AVAILABLE,
):
    values = values or {}
    definitions = tuple(
        _definition(
            identifier,
            values.get(identifier, 1.0),
            availability=availability if identifier in TARGET_IDS else AvailabilityStatus.AVAILABLE,
        )
        for identifier in identifiers
    )
    profile = make_custom_profile(
        identifiers,
        identifier="synthetic-bcut-evidence",
        status=ProfileStatus.PROPOSED,
        selection_rationale=(
            "Synthetic partial BCUT selection for focused diagnostic tests."
        ),
    )
    return DescriptorEngine(DescriptorCatalog(definitions)), profile


def _confirmed_probe(
    molecule,
    *,
    probe_id,
    molecule_position,
    molecule_id,
    selected_member_references,
):
    return SharedBCUTProbe(
        probe_id=probe_id,
        molecule_position=molecule_position,
        molecule_id=molecule_id,
        policy="synthetic BCUT policy",
        selected_member_references=selected_member_references,
        vector_error_type="ValueError",
        vector_error_message=MISSING_NA,
        explicit_element="Na",
        contrast_attempted=True,
        contrast_error_type="ValueError",
        contrast_error_message=MISSING_NA,
        contrast_element="Na",
    )


def _accept_synthetic_members(monkeypatch, probe_factory=_confirmed_probe):
    monkeypatch.setattr(
        diagnostics,
        "_verify_bcut_provider",
        lambda: ({descriptor_id: object() for descriptor_id in TARGET_IDS}, None),
    )
    monkeypatch.setattr(diagnostics, "_verify_bcut_member", lambda item, registry: None)
    monkeypatch.setattr(diagnostics, "_probe_bcut_vector", probe_factory)


def _components(kind=ProbeObservationKind.FINITE):
    return tuple(
        BCUTVectorComponent(
            index,
            descriptor_id,
            kind,
            float(index) if kind is ProbeObservationKind.FINITE else None,
        )
        for index, descriptor_id in enumerate(TARGET_IDS)
    )


def test_rule_registration_preserves_exact_vector_order_and_provenance():
    assert BCUT_RULE.rule_id == "D06-BCUT-01"
    assert BCUT_RULE.revision == "1"
    assert BCUT_RULE.descriptor_ids == TARGET_IDS
    assert BCUT_RULE.provider == "rdkit"
    assert BCUT_RULE.provider_version == "2026.03.2"
    assert BCUT_RULE.implementation_references == tuple(
        "rdkit.Chem.Descriptors.descList:"
        f"{descriptor_id} -> rdkit.Chem.ChemUtils.DescriptorUtilities:"
        f"{descriptor_id}"
        for descriptor_id in TARGET_IDS
    )


@pytest.mark.skipif(
    rdBase.rdkitVersion != "2026.03.2",
    reason="Provider-specific evidence requires RDKit 2026.03.2",
)
def test_actual_target_batch_reproduces_suppressed_missing_parameter_route():
    profile = make_custom_profile(
        TARGET_IDS,
        identifier="actual-bcut-diagnostic",
        status=ProfileStatus.PROPOSED,
    )
    inputs = (
        MoleculeInput("ethanol", "CCO"),
        MoleculeInput("acetate", "CC(=O)[O-]"),
        MoleculeInput("sodium_acetate", "CC(=O)[O-].[Na+]"),
        MoleculeInput("sodium", "[Na+]"),
    )

    batch, evidence, probes = diagnose_bcut_descriptors(
        DescriptorEngine(build_full_catalog()), inputs, profile
    )

    assert batch.cell_count == 32
    assert sum(
        cell.invocation_attempted
        for molecule in batch.molecules
        for cell in molecule.descriptors
    ) == 32
    assert [molecule.status_counts["calculated"] for molecule in batch.molecules] == [
        8,
        8,
        0,
        0,
    ]
    assert [molecule.status_counts["non_finite"] for molecule in batch.molecules] == [
        0,
        0,
        8,
        8,
    ]
    if len(probes) != 2:
        # Capture the provider's actual documentation; do not bypass accreditation.
        print("BCUT2D provider docstring:", repr(diagnostics.rdMolDescriptors.BCUT2D.__doc__))
        print("Gasteiger provider docstring:", repr(diagnostics.rdPartialCharges.ComputeGasteigerCharges.__doc__))
    assert len(probes) == 2, {
        "probe_count": len(probes),
        "evaluations": sorted({
            (evaluation.evidence_status.value, evaluation.reason)
            for item in evidence
            for evaluation in item.rule_evaluations
        }),
    }
    assert [probe.molecule_id for probe in probes] == ["sodium_acetate", "sodium"]
    assert all(probe.vector_error_type == "ValueError" for probe in probes)
    assert all(probe.vector_error_message == MISSING_NA for probe in probes)
    assert all(probe.explicit_element == "Na" for probe in probes)
    assert all(probe.contrast_attempted for probe in probes)
    assert all(probe.contrast_error_type == "ValueError" for probe in probes)
    assert all(probe.contrast_error_message == MISSING_NA for probe in probes)
    assert all(probe.contrast_element == "Na" for probe in probes)
    assert all(len(probe.selected_member_references) == 8 for probe in probes)
    assert probes[0].selected_member_references == tuple(
        f"{descriptor_id}[index={index}]"
        for index, descriptor_id in enumerate(TARGET_IDS)
    )

    statuses = [
        {item.rule_evaluations[0].evidence_status for item in evidence[start:start + 8]}
        for start in range(0, 32, 8)
    ]
    assert statuses == [
        {EvidenceStatus.NOT_TRIGGERED},
        {EvidenceStatus.NOT_TRIGGERED},
        {EvidenceStatus.CONFIRMED},
        {EvidenceStatus.CONFIRMED},
    ]
    assert all(
        item.rule_evaluations[0].category
        == "suppressed_bcut_vector_missing_gasteiger_exception"
        for item in evidence[16:]
    )

    assert [cell.value for cell in batch.molecules[0].descriptors] == pytest.approx(
        ETHANOL_REFERENCE
    )
    assert [cell.value for cell in batch.molecules[1].descriptors] == pytest.approx(
        ACETATE_REFERENCE
    )
    assert [
        context.to_dict()["provider_parameter_evidence"]["known_defaults"]
        for context in batch.context.descriptors
    ] == [{"index": index} for index in range(8)]
    assert batch.molecules[2].raw_smiles == "CC(=O)[O-].[Na+]"
    assert "[Na+]" in batch.molecules[2].canonical_isomeric_smiles
    assert all(
        item.descriptor_result is batch.molecules[item.molecule_position].descriptors[
            item.descriptor_position
        ]
        for item in evidence
    )
    assert all(item.engine_batch_sha256 == batch.canonical_sha256 for item in evidence)
    assert tuple(item.smiles for item in inputs) == (
        "CCO",
        "CC(=O)[O-]",
        "CC(=O)[O-].[Na+]",
        "[Na+]",
    )
    for item in (*evidence, *probes):
        json.dumps(item.to_dict(), allow_nan=False)


def test_subset_mixed_profile_probes_only_triggered_member(monkeypatch):
    calls = []

    def fake_probe(molecule, **identity):
        calls.append(identity)
        return _confirmed_probe(molecule, **identity)

    _accept_synthetic_members(monkeypatch, fake_probe)
    engine, profile = _synthetic_engine(
        ("BCUT2D_CHGHI", "other_scalar"),
        values={"BCUT2D_CHGHI": float("nan")},
    )

    batch, evidence, probes = diagnose_bcut_descriptors(
        engine, (MoleculeInput("mixed", "CCO"),), profile
    )

    assert len(calls) == 1
    assert len(probes) == 1
    assert probes[0].selected_member_references == ("BCUT2D_CHGHI[index=2]",)
    assert evidence[0].rule_evaluations[0].evidence_status is EvidenceStatus.CONFIRMED
    assert evidence[1].rule_evaluations == ()
    assert evidence[0].descriptor_result is batch.molecules[0].descriptors[0]


def test_duplicate_inputs_at_distinct_positions_do_not_share_probe(monkeypatch):
    calls = []

    def fake_probe(molecule, **identity):
        calls.append(identity)
        return _confirmed_probe(molecule, **identity)

    _accept_synthetic_members(monkeypatch, fake_probe)
    engine, profile = _synthetic_engine(
        ("BCUT2D_MWHI",), values={"BCUT2D_MWHI": float("nan")}
    )

    _, evidence, probes = diagnose_bcut_descriptors(
        engine,
        (MoleculeInput("first", "CCO"), MoleculeInput("second", "CCO")),
        profile,
    )

    assert [probe.probe_id for probe in probes] == [
        "D06-BCUT-01:probe:0",
        "D06-BCUT-01:probe:1",
    ]
    assert [probe.molecule_id for probe in probes] == ["first", "second"]
    assert [item.rule_evaluations[0].shared_probe_id for item in evidence] == [
        probes[0].probe_id,
        probes[1].probe_id,
    ]
    assert len(calls) == 2


def test_finite_no_trigger_and_uninvoked_cells_create_no_probe(monkeypatch):
    def forbidden_probe(*args, **kwargs):
        raise AssertionError("BCUT probe must not run")

    _accept_synthetic_members(monkeypatch, forbidden_probe)
    finite_engine, finite_profile = _synthetic_engine(("BCUT2D_MWHI",))
    blocked_engine, blocked_profile = _synthetic_engine(
        ("BCUT2D_MWHI",),
        values={"BCUT2D_MWHI": float("nan")},
        availability=AvailabilityStatus.UNAVAILABLE,
    )

    finite = diagnose_bcut_descriptors(
        finite_engine, (MoleculeInput("finite", "CCO"),), finite_profile
    )
    blocked = diagnose_bcut_descriptors(
        blocked_engine, (MoleculeInput("blocked", "CCO"),), blocked_profile
    )

    assert finite[2] == ()
    assert blocked[2] == ()
    assert finite[1][0].rule_evaluations[0].evidence_status is EvidenceStatus.NOT_TRIGGERED
    assert blocked[1][0].rule_evaluations[0].evidence_status is EvidenceStatus.NOT_EVALUATED


@pytest.mark.parametrize(
    "failure",
    [
        "Unaccredited RDKit version",
        "Ambiguous safe-registry binding",
        "Substituted BCUT wrapper",
        "Unverified parameter override",
    ],
)
def test_unaccredited_configuration_records_no_probe(monkeypatch, failure):
    monkeypatch.setattr(diagnostics, "_verify_bcut_provider", lambda: (None, failure))
    monkeypatch.setattr(
        diagnostics,
        "_probe_bcut_vector",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no probe")),
    )
    engine, profile = _synthetic_engine(
        ("BCUT2D_MWHI",), values={"BCUT2D_MWHI": float("nan")}
    )

    _, evidence, probes = diagnose_bcut_descriptors(
        engine, (MoleculeInput("mol", "CCO"),), profile
    )

    assert probes == ()
    assert evidence[0].rule_evaluations[0].evidence_status is EvidenceStatus.NOT_EVALUATED
    assert evidence[0].rule_evaluations[0].reason == failure


def test_provider_accreditation_rejects_callable_object_without_probe(monkeypatch):
    descriptor_id = "BCUT2D_MWHI"

    class Substitute:
        def __call__(self, mol, index=0):
            raise AssertionError("Substitute must not be invoked")

    substitute = Substitute()
    monkeypatch.setattr(diagnostics.rdBase, "rdkitVersion", "2026.03.2")
    monkeypatch.setattr(Descriptors, descriptor_id, substitute)
    monkeypatch.setattr(
        Descriptors,
        "descList",
        [(name, substitute if name == descriptor_id else fn)
         for name, fn in Descriptors.descList],
    )

    def forbidden_probe(*args, **kwargs):
        raise AssertionError("Unaccredited wrapper must not trigger a probe")

    monkeypatch.setattr(diagnostics, "_probe_bcut_vector", forbidden_probe)
    engine, profile = _synthetic_engine(
        (descriptor_id,), values={descriptor_id: float("nan")}
    )
    batch, evidence, probes = diagnose_bcut_descriptors(
        engine, (MoleculeInput("mol", "CCO"),), profile
    )

    cell = batch.molecules[0].descriptors[0]
    assert cell.invocation_attempted
    assert cell.status.value == "non_finite"
    assert evidence[0].descriptor_result is cell
    assert probes == ()
    evaluation = evidence[0].rule_evaluations[0]
    assert evaluation.evidence_status is EvidenceStatus.NOT_EVALUATED
    assert descriptor_id in evaluation.reason
    assert "not a Python function" in evaluation.reason
    assert evaluation.shared_probe_id is None


@pytest.mark.parametrize(
    "documented_overload",
    (
        "BCUT2D( (rdkit.Chem.rdchem.Mol)mol) -> list",
        "BCUT2D( (Mol)mol) -> list",
    ),
)
def test_provider_accreditation_accepts_supported_vector_overloads(
    monkeypatch, documented_overload
):
    owner = Descriptors.BCUT2D_MWHI.__closure__[0].cell_contents
    original_bcut = diagnostics.rdMolDescriptors.BCUT2D

    def documented_bcut(molecule):
        return original_bcut(molecule)

    documented_bcut.__doc__ = documented_overload
    monkeypatch.setattr(owner, "func", documented_bcut)
    monkeypatch.setattr(diagnostics.rdMolDescriptors, "BCUT2D", documented_bcut)

    registry, failure = diagnostics._verify_bcut_provider()

    assert failure is None
    assert registry is not None


@pytest.mark.parametrize(
    "documented_overload",
    (
        "BCUT2D( (object)mol) -> list",
        "BCUT2D( (Mol)mol, (int)index) -> float",
    ),
)
def test_provider_accreditation_rejects_unsupported_vector_overloads(
    monkeypatch, documented_overload
):
    owner = Descriptors.BCUT2D_MWHI.__closure__[0].cell_contents
    original_bcut = diagnostics.rdMolDescriptors.BCUT2D

    def documented_bcut(molecule):
        return original_bcut(molecule)

    documented_bcut.__doc__ = documented_overload
    monkeypatch.setattr(owner, "func", documented_bcut)
    monkeypatch.setattr(diagnostics.rdMolDescriptors, "BCUT2D", documented_bcut)

    registry, failure = diagnostics._verify_bcut_provider()

    assert registry is None
    assert failure == "Documented default BCUT2D vector overload is unverified"


def test_member_accreditation_rejects_override_and_substituted_callable():
    wrapper = Descriptors.BCUT2D_MWHI
    definition = SimpleNamespace(
        identifier="BCUT2D_MWHI",
        output_name="BCUT2D_MWHI",
        provider="rdkit",
        provider_version="2026.03.2",
        definition_version="1",
        implementation_reference=(
            "rdkit.Chem.Descriptors.descList:BCUT2D_MWHI -> "
            "rdkit.Chem.ChemUtils.DescriptorUtilities:BCUT2D_MWHI"
        ),
        parameter_names=(),
        calculator=wrapper,
    )
    item = SimpleNamespace(definition=definition, parameters=(("index", 0),))
    registry = {"BCUT2D_MWHI": wrapper}

    assert "parameter overrides" in diagnostics._verify_bcut_member(item, registry)
    item.parameters = ()
    definition.calculator = lambda molecule: float("nan")
    assert "callable identity" in diagnostics._verify_bcut_member(item, registry)


def test_reparse_mismatch_is_unresolved_without_probe(monkeypatch):
    _accept_synthetic_members(
        monkeypatch,
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no probe")),
    )
    monkeypatch.setattr(
        diagnostics,
        "_metadata_mismatch",
        lambda parsed, result: "synthetic literal metadata mismatch",
    )
    engine, profile = _synthetic_engine(
        ("BCUT2D_MWHI",), values={"BCUT2D_MWHI": float("nan")}
    )

    _, evidence, probes = diagnose_bcut_descriptors(
        engine, (MoleculeInput("mol", "CCO"),), profile
    )

    assert probes == ()
    assert evidence[0].rule_evaluations[0].evidence_status is EvidenceStatus.UNRESOLVED
    assert evidence[0].rule_evaluations[0].shared_probe_id is None


@pytest.mark.parametrize(
    "probe",
    [
        SharedBCUTProbe(
            "finite",
            0,
            "mol",
            "synthetic",
            ("BCUT2D_MWHI[index=0]",),
            components=_components(),
        ),
        SharedBCUTProbe(
            "nonfinite",
            0,
            "mol",
            "synthetic",
            ("BCUT2D_MWHI[index=0]",),
            components=_components(ProbeObservationKind.NAN),
        ),
        SharedBCUTProbe(
            "malformed",
            0,
            "mol",
            "synthetic",
            ("BCUT2D_MWHI[index=0]",),
            error="Malformed BCUT2D vector length 1; expected 8",
        ),
    ],
)
def test_finite_nonfinite_and_malformed_vector_outcomes_remain_unresolved(probe):
    evaluation = diagnostics._evaluate_bcut_cell(probe)

    assert evaluation.evidence_status is EvidenceStatus.UNRESOLVED
    assert evaluation.causal_observations == ()
    json.dumps(probe.to_dict(), allow_nan=False)


def test_different_vector_exception_does_not_run_contrast_or_assign_cause(monkeypatch):
    def fail_vector(molecule):
        raise RuntimeError("synthetic eigensolver failure")

    monkeypatch.setattr(diagnostics.rdMolDescriptors, "BCUT2D", fail_vector)
    monkeypatch.setattr(
        diagnostics.rdPartialCharges,
        "ComputeGasteigerCharges",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no contrast")),
    )

    probe = diagnostics._probe_bcut_vector(
        Chem.MolFromSmiles("CCO"),
        probe_id="different",
        molecule_position=0,
        molecule_id="mol",
        selected_member_references=("BCUT2D_MWHI[index=0]",),
    )
    evaluation = diagnostics._evaluate_bcut_cell(probe)

    assert probe.vector_error_type == "RuntimeError"
    assert probe.contrast_attempted is False
    assert probe.explicit_element is None
    assert evaluation.evidence_status is EvidenceStatus.UNRESOLVED
    assert evaluation.causal_observations == ()


def test_failed_strict_contrast_is_unresolved(monkeypatch):
    def missing_vector(molecule):
        raise ValueError(MISSING_NA)

    monkeypatch.setattr(diagnostics.rdMolDescriptors, "BCUT2D", missing_vector)
    monkeypatch.setattr(
        diagnostics.rdPartialCharges,
        "ComputeGasteigerCharges",
        lambda molecule, n_iter, strict: None,
    )

    probe = diagnostics._probe_bcut_vector(
        Chem.MolFromSmiles("[Na+]"),
        probe_id="failed-contrast",
        molecule_position=0,
        molecule_id="sodium",
        selected_member_references=("BCUT2D_MWHI[index=0]",),
    )
    evaluation = diagnostics._evaluate_bcut_cell(probe)

    assert probe.contrast_attempted is True
    assert probe.contrast_error_type is None
    assert evaluation.evidence_status is EvidenceStatus.UNRESOLVED
    assert evaluation.causal_observations == ()


def test_unknown_element_message_is_not_promoted_to_gasteiger_cause(monkeypatch):
    def unknown_vector(molecule):
        raise ValueError("unknown element encountered")

    monkeypatch.setattr(diagnostics.rdMolDescriptors, "BCUT2D", unknown_vector)
    monkeypatch.setattr(
        diagnostics.rdPartialCharges,
        "ComputeGasteigerCharges",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no contrast")),
    )

    probe = diagnostics._probe_bcut_vector(
        Chem.MolFromSmiles("[Xe]"),
        probe_id="unknown",
        molecule_position=0,
        molecule_id="xenon",
        selected_member_references=("BCUT2D_MWHI[index=0]",),
    )
    evaluation = diagnostics._evaluate_bcut_cell(probe)

    assert probe.explicit_element is None
    assert probe.contrast_attempted is False
    assert evaluation.evidence_status is EvidenceStatus.UNRESOLVED
    assert evaluation.causal_observations == ()
