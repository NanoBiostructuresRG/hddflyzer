# SPDX-License-Identifier: LGPL-3.0-or-later

"""Single-batch integration tests for internal descriptor diagnostics."""

from collections import Counter

import pytest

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
    make_custom_profile,
)
from hddflyzer.chem.descriptors.descriptor_diagnostics import (
    ProbeObservation,
    ProbeObservationKind,
    ReplayValue,
    SharedBCUTProbe,
    SharedChargeProbe,
)
from hddflyzer.chem.descriptors.engine import BatchResult, ExecutionContext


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


class _OneShotInputs:
    def __init__(self, *items):
        self.items = items
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        if self.iterations != 1:
            raise AssertionError("molecular inputs were materialized more than once")
        yield from self.items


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
        definition="Controlled scalar descriptor fixture",
        source="tests.test_descriptor_diagnostics_integration",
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
    calls = Counter()
    values = {CHARGE_ID: 1.25, BCUT_ID: float("nan"), OTHER_ID: 7.0}
    definitions = tuple(
        _definition(
            identifier,
            values.get(identifier, 3.0),
            calls,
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
        identifier="synthetic-integrated-diagnostics",
        status=ProfileStatus.PROPOSED,
        selection_rationale="Controlled partial selection for integration tests.",
    )
    return DescriptorEngine(DescriptorCatalog(definitions)), profile, calls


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
            policy="controlled charge policy",
            observations=(
                ProbeObservation(0, 6, ProbeObservationKind.FINITE, 1.25),
            ),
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
            policy="controlled BCUT policy",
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


def test_mixed_rules_share_exactly_one_batch_and_preserve_all_cells(monkeypatch):
    engine, profile, scalar_calls = _synthetic_engine()
    inputs = _OneShotInputs(MoleculeInput("mol-1", "CCO"))
    engine_calls = Counter()
    hash_calls = Counter()
    original_calculate_batch = engine.calculate_batch
    original_context_hash = ExecutionContext.canonical_sha256.fget
    original_batch_hash = BatchResult.canonical_sha256.fget

    def counted_batch(*args, **kwargs):
        engine_calls["batch"] += 1
        return original_calculate_batch(*args, **kwargs)

    def counted_context_hash(self):
        hash_calls["context"] += 1
        return original_context_hash(self)

    def counted_batch_hash(self):
        hash_calls["batch"] += 1
        return original_batch_hash(self)

    with monkeypatch.context() as controlled:
        probe_calls = _install_controlled_rules(controlled)
        controlled.setattr(engine, "calculate_batch", counted_batch)
        controlled.setattr(
            ExecutionContext,
            "canonical_sha256",
            property(counted_context_hash),
        )
        controlled.setattr(
            BatchResult,
            "canonical_sha256",
            property(counted_batch_hash),
        )
        batch, evidence, charge_probes, bcut_probes = (
            diagnostics._analyze_descriptor_diagnostics(engine, inputs, profile)
        )

        assert engine_calls == {"batch": 1}
        # One engine access, one coordinator access, and one access embedded in
        # the single batch fingerprint; neither collector recomputes a hash.
        assert hash_calls == {"context": 3, "batch": 1}
        assert probe_calls == {"charge": 1, "bcut": 1}

    cells = tuple(cell for molecule in batch.molecules for cell in molecule.descriptors)
    assert inputs.iterations == 1
    assert scalar_calls == {CHARGE_ID: 1, BCUT_ID: 1, OTHER_ID: 1}
    assert len(evidence) == batch.cell_count == len(cells) == 3
    assert tuple(
        (item.molecule_position, item.descriptor_position) for item in evidence
    ) == ((0, 0), (0, 1), (0, 2))
    assert len({(item.molecule_position, item.descriptor_position) for item in evidence}) == 3
    assert all(item.descriptor_result is cell for item, cell in zip(evidence, cells))
    assert all(
        item.execution_context_sha256 == batch.context.canonical_sha256
        and item.engine_batch_sha256 == batch.canonical_sha256
        for item in evidence
    )
    assert [[rule.rule_id for rule in item.rule_evaluations] for item in evidence] == [
        ["D06-CHG-01"],
        ["D06-BCUT-01"],
        [],
    ]
    assert [probe.probe_id for probe in charge_probes] == ["D06-CHG-01:probe:0"]
    assert [probe.probe_id for probe in bcut_probes] == ["D06-BCUT-01:probe:0"]
    assert charge_probes[0].probe_id != bcut_probes[0].probe_id
    assert evidence[0].rule_evaluations[0].shared_probe_id == charge_probes[0].probe_id
    assert evidence[1].rule_evaluations[0].shared_probe_id == bcut_probes[0].probe_id


def test_empty_input_still_uses_one_batch_without_cells_or_probes(monkeypatch):
    engine, profile, scalar_calls = _synthetic_engine()
    probe_calls = _install_controlled_rules(monkeypatch)
    original_calculate_batch = engine.calculate_batch
    engine_calls = Counter()

    def counted_batch(*args, **kwargs):
        engine_calls["batch"] += 1
        return original_calculate_batch(*args, **kwargs)

    monkeypatch.setattr(engine, "calculate_batch", counted_batch)
    batch, evidence, charge_probes, bcut_probes = (
        diagnostics._analyze_descriptor_diagnostics(engine, (), profile)
    )

    assert engine_calls == {"batch": 1}
    assert batch.cell_count == 0
    assert evidence == charge_probes == bcut_probes == ()
    assert scalar_calls == probe_calls == {}


@pytest.mark.parametrize(
    ("molecules", "unavailable", "expected_scalar_calls"),
    [
        ((MoleculeInput("invalid", "C1"),), (), {}),
        (
            (MoleculeInput("valid", "CCO"),),
            (CHARGE_ID, BCUT_ID),
            {OTHER_ID: 1},
        ),
    ],
)
def test_invalid_and_noninvoked_cells_never_create_probes(
    monkeypatch,
    molecules,
    unavailable,
    expected_scalar_calls,
):
    engine, profile, scalar_calls = _synthetic_engine(unavailable=unavailable)
    probe_calls = _install_controlled_rules(monkeypatch)

    batch, evidence, charge_probes, bcut_probes = (
        diagnostics._analyze_descriptor_diagnostics(engine, molecules, profile)
    )

    assert batch.cell_count == len(evidence) == 3
    assert charge_probes == bcut_probes == ()
    assert probe_calls == {}
    assert scalar_calls == expected_scalar_calls
    assert [item.rule_evaluations[0].evidence_status.value for item in evidence[:2]] == [
        "not_evaluated",
        "not_evaluated",
    ]
    assert evidence[2].rule_evaluations == ()


def test_profile_without_rule_members_has_no_evaluations_or_probes(monkeypatch):
    engine, profile, scalar_calls = _synthetic_engine((OTHER_ID,))
    probe_calls = _install_controlled_rules(monkeypatch)

    batch, evidence, charge_probes, bcut_probes = (
        diagnostics._analyze_descriptor_diagnostics(
            engine, (MoleculeInput("mol-1", "CCO"),), profile
        )
    )

    assert batch.cell_count == len(evidence) == 1
    assert evidence[0].rule_evaluations == ()
    assert charge_probes == bcut_probes == ()
    assert probe_calls == {}
    assert scalar_calls == {OTHER_ID: 1}


def test_existing_single_family_entry_points_keep_independent_outputs(monkeypatch):
    engine, profile, scalar_calls = _synthetic_engine()
    probe_calls = _install_controlled_rules(monkeypatch)
    original_calculate_batch = engine.calculate_batch
    engine_calls = Counter()

    def counted_batch(*args, **kwargs):
        engine_calls["batch"] += 1
        return original_calculate_batch(*args, **kwargs)

    monkeypatch.setattr(engine, "calculate_batch", counted_batch)
    inputs = (MoleculeInput("mol-1", "CCO"),)
    charge_batch, charge_evidence, charge_probes = (
        diagnostics.diagnose_partial_charge_descriptors(engine, inputs, profile)
    )
    bcut_batch, bcut_evidence, bcut_probes = diagnostics.diagnose_bcut_descriptors(
        engine, inputs, profile
    )

    assert engine_calls == {"batch": 2}
    assert charge_batch.cell_count == bcut_batch.cell_count == 3
    assert [[rule.rule_id for rule in item.rule_evaluations] for item in charge_evidence] == [
        ["D06-CHG-01"],
        [],
        [],
    ]
    assert [[rule.rule_id for rule in item.rule_evaluations] for item in bcut_evidence] == [
        [],
        ["D06-BCUT-01"],
        [],
    ]
    assert len(charge_probes) == len(bcut_probes) == 1
    assert probe_calls == {"charge": 1, "bcut": 1}
    assert scalar_calls == {CHARGE_ID: 2, BCUT_ID: 2, OTHER_ID: 2}
