# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for Increment 03 unified in-memory calculation semantics."""

import inspect
import json
from dataclasses import replace

import numpy as np
import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from hddflyzer.chem.descriptors import (
    AvailabilityStatus,
    DescriptorCatalog,
    DescriptorDefinition,
    DescriptorEngine,
    DescriptorEngineError,
    DescriptorReason,
    DescriptorRequest,
    DescriptorResultStatus,
    Dimensionality,
    DuplicateMoleculeIdentifierError,
    ExecutionMode,
    ImplementationStatus,
    MoleculeInput,
    ProfileDefinition,
    ProfileStatus,
    ProfileType,
    ScientificStatus,
    SupportStatus,
    UnsupportedProfileError,
    build_complete_rdkit_profile,
    build_full_catalog_reconciliation,
    calculate_batch,
    calculate_molecule,
    resolve_profile,
)


def _definition(
    identifier,
    calculator,
    *,
    provider="fixture",
    parameters=(),
    requirements=("molecule_2d",),
    availability=AvailabilityStatus.AVAILABLE,
    support=SupportStatus.SUPPORTED,
    dimensionality=Dimensionality.ONE_D_TWO_D,
    aliases=(),
):
    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider=provider,
        calculator=calculator,
        family="test",
        definition="Test-only scalar descriptor",
        source="tests.test_descriptor_engine",
        unit_or_convention="test",
        dimensionality=dimensionality,
        provider_version="test-1",
        requirements=requirements,
        parameter_names=parameters,
        support_status=support,
        availability=availability,
        implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
        scientific_status=ScientificStatus.NOT_REVIEWED,
        aliases=aliases,
        implementation_reference=f"tests.test_descriptor_engine:{identifier}",
    )


def _profile(*requests, status=ProfileStatus.EXECUTABLE, identifier="fixture"):
    return ProfileDefinition(
        identifier=identifier,
        profile_type=ProfileType.CUSTOM,
        version="1",
        status=status,
        members=tuple(
            request
            if isinstance(request, DescriptorRequest)
            else DescriptorRequest.create(request)
            for request in requests
        ),
        description="Test-only explicit profile",
    )


def _one(calculator, **definition_kwargs):
    definition = _definition("fixture", calculator, **definition_kwargs)
    catalog = DescriptorCatalog((definition,))
    profile = _profile("fixture")
    return DescriptorEngine(catalog), profile


def _cell(calculator, *, mode=ExecutionMode.STRICT, **definition_kwargs):
    engine, profile = _one(calculator, **definition_kwargs)
    return engine.calculate_molecule("mol", "CCO", profile, mode=mode).descriptors[0]


def test_strict_executes_supported_executable_profile_and_preserves_zero():
    cell = _cell(lambda molecule: 0)

    assert cell.status is DescriptorResultStatus.CALCULATED
    assert cell.reason is DescriptorReason.CALCULATED
    assert cell.value == 0
    assert isinstance(cell.value, int)
    assert cell.invocation_attempted is True
    assert cell.invocation_mode is ExecutionMode.STRICT
    assert cell.diagnostic_execution is False


@pytest.mark.parametrize(
    "dimensionality", [Dimensionality.UNKNOWN, Dimensionality.DERIVED]
)
def test_strict_rejects_supported_non_1d_2d_before_invocation(dimensionality):
    calls = []
    definition = _definition(
        "outside_boundary",
        lambda molecule: calls.append(molecule) or 1,
        dimensionality=dimensionality,
    )

    with pytest.raises(DescriptorEngineError, match="dimensionality=1d_2d"):
        DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
            "mol", "CCO", _profile("outside_boundary")
        )
    assert calls == []


def test_strict_rejects_proposed_complete_profile_without_invocation():
    reconciliation = build_full_catalog_reconciliation()
    profile = build_complete_rdkit_profile(reconciliation.inventory)

    with pytest.raises(UnsupportedProfileError, match="not executable"):
        DescriptorEngine(reconciliation.catalog).calculate_molecule(
            "ethanol", "CCO", profile
        )


def test_engine_rejects_pre_resolved_profile_policy_bypass():
    engine, profile = _one(lambda molecule: 1)
    resolved = resolve_profile(
        profile,
        engine.catalog,
        require_executable=True,
        capabilities=frozenset({"molecule", "molecule_2d"}),
    )

    with pytest.raises(DescriptorEngineError, match="pre-resolved"):
        engine.calculate_molecule("mol", "CCO", resolved)


def test_diagnostic_executes_rdkit_candidate_without_promoting_catalog_state():
    cell = _cell(
        lambda molecule: 2.5,
        mode=ExecutionMode.DIAGNOSTIC,
        provider="rdkit",
        requirements=("molecule", "coordinate_requirements_unreviewed"),
        support=SupportStatus.CANDIDATE,
        dimensionality=Dimensionality.UNKNOWN,
    )

    assert cell.status is DescriptorResultStatus.CALCULATED
    assert cell.value == 2.5
    assert cell.diagnostic_execution is True
    assert cell.support_status == "candidate"
    assert cell.scientific_status == "not_reviewed"


def test_diagnostic_marks_supported_invocation_as_diagnostic_too():
    cell = _cell(lambda molecule: 1.0, mode=ExecutionMode.DIAGNOSTIC)
    assert cell.status is DescriptorResultStatus.CALCULATED
    assert cell.invocation_attempted is True
    assert cell.invocation_mode is ExecutionMode.DIAGNOSTIC
    assert cell.diagnostic_execution is True


@pytest.mark.parametrize(
    "dimensionality", [Dimensionality.UNKNOWN, Dimensionality.DERIVED]
)
def test_diagnostic_blocks_supported_non_1d_2d_callable(dimensionality):
    calls = []
    cell = _cell(
        lambda molecule: calls.append(molecule) or 1,
        mode=ExecutionMode.DIAGNOSTIC,
        dimensionality=dimensionality,
    )

    assert calls == []
    assert cell.status is DescriptorResultStatus.NOT_APPLICABLE
    assert cell.reason is DescriptorReason.DIMENSIONALITY_NOT_AUTHORIZED
    assert cell.invocation_attempted is False


def test_diagnostic_rdkit_candidate_requires_explicit_pending_coordinates():
    calls = []
    cell = _cell(
        lambda molecule: calls.append(molecule) or 1,
        mode=ExecutionMode.DIAGNOSTIC,
        provider="rdkit",
        support=SupportStatus.CANDIDATE,
        dimensionality=Dimensionality.UNKNOWN,
        requirements=("molecule",),
    )

    assert calls == []
    assert cell.status is DescriptorResultStatus.UNAVAILABLE
    assert cell.reason is DescriptorReason.CANDIDATE_POLICY_BLOCKED


def test_diagnostic_blocks_non_rdkit_candidate_callable():
    calls = []
    cell = _cell(
        lambda molecule: calls.append(molecule) or 3,
        mode=ExecutionMode.DIAGNOSTIC,
        support=SupportStatus.CANDIDATE,
    )

    assert calls == []
    assert cell.status is DescriptorResultStatus.UNAVAILABLE
    assert cell.reason is DescriptorReason.CANDIDATE_POLICY_BLOCKED
    assert cell.invocation_attempted is False


def test_diagnostic_never_invokes_conformer_dependent_callable():
    calls = []
    cell = _cell(
        lambda molecule: calls.append(molecule) or 3,
        mode=ExecutionMode.DIAGNOSTIC,
        requirements=("conformer_3d",),
        availability=AvailabilityStatus.DEFERRED,
        support=SupportStatus.DEFERRED,
        dimensionality=Dimensionality.THREE_D,
    )

    assert calls == []
    assert cell.status is DescriptorResultStatus.NOT_APPLICABLE
    assert cell.reason is DescriptorReason.CONFORMER_REQUIRED


@pytest.mark.parametrize(
    ("availability", "support", "calculator", "reason"),
    [
        (
            AvailabilityStatus.UNAVAILABLE,
            SupportStatus.UNSUPPORTED,
            None,
            DescriptorReason.AVAILABILITY_UNAVAILABLE,
        ),
        (
            AvailabilityStatus.DEFERRED,
            SupportStatus.DEFERRED,
            None,
            DescriptorReason.AVAILABILITY_DEFERRED,
        ),
        (
            AvailabilityStatus.AVAILABLE,
            SupportStatus.UNSUPPORTED,
            lambda molecule: 1,
            DescriptorReason.SUPPORT_UNSUPPORTED,
        ),
    ],
)
def test_diagnostic_unavailable_states_are_explicit(
    availability, support, calculator, reason
):
    definition = _definition(
        "fixture",
        calculator,
        availability=availability,
        support=support,
    )
    # DescriptorDefinition forbids AVAILABLE without a callable; other states
    # intentionally permit a missing implementation.
    cell = DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
        "mol", "CCO", _profile("fixture", status=ProfileStatus.PROPOSED), mode="diagnostic"
    ).descriptors[0]

    assert cell.status is DescriptorResultStatus.UNAVAILABLE
    assert cell.reason is reason
    assert cell.value is None


def test_diagnostic_reports_unmet_requirement_without_invocation():
    calls = []
    cell = _cell(
        lambda molecule: calls.append(molecule) or 1,
        mode="diagnostic",
        requirements=("external_grid",),
    )

    assert calls == []
    assert cell.status is DescriptorResultStatus.NOT_APPLICABLE
    assert cell.reason is DescriptorReason.REQUIREMENT_UNMET
    assert cell.unmet_requirements == ("external_grid",)


def test_calculator_exception_is_cell_error_and_batch_continues():
    def broken(molecule):
        raise RuntimeError("deliberate failure")

    catalog = DescriptorCatalog(
        (_definition("broken", broken), _definition("working", lambda molecule: 4))
    )
    result = DescriptorEngine(catalog).calculate_molecule(
        "mol", "CCO", _profile("broken", "working")
    )

    assert result.descriptors[0].status is DescriptorResultStatus.CALCULATION_ERROR
    assert result.descriptors[0].reason is DescriptorReason.CALCULATOR_EXCEPTION
    assert result.descriptors[0].error_type == "RuntimeError"
    assert result.descriptors[1].value == 4


def test_base_exception_is_not_swallowed():
    def interrupt(molecule):
        raise KeyboardInterrupt()

    engine, profile = _one(interrupt)
    with pytest.raises(KeyboardInterrupt):
        engine.calculate_molecule("mol", "CCO", profile)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_results_are_never_serialized_as_numbers(value):
    cell = _cell(lambda molecule: value)

    assert cell.status is DescriptorResultStatus.NON_FINITE
    assert cell.reason is DescriptorReason.RESULT_NON_FINITE
    assert cell.value is None


@pytest.mark.parametrize(
    "value",
    [True, np.bool_(False), None, "1.0", [1.0], np.array([1.0]), 1 + 2j],
)
def test_non_real_or_non_scalar_results_are_calculation_errors(value):
    cell = _cell(lambda molecule: value)

    assert cell.status is DescriptorResultStatus.CALCULATION_ERROR
    assert cell.reason is DescriptorReason.INVALID_RESULT_TYPE
    assert cell.value is None


def test_python_and_numpy_numeric_scalars_preserve_integer_precision():
    huge = 10**100
    catalog = DescriptorCatalog(
        (
            _definition("huge", lambda molecule: huge),
            _definition("numpy_int", lambda molecule: np.int64(7)),
            _definition("numpy_float", lambda molecule: np.float64(1.25)),
        )
    )
    cells = DescriptorEngine(catalog).calculate_molecule(
        "mol", "CCO", _profile("huge", "numpy_int", "numpy_float")
    ).descriptors

    assert [cell.value for cell in cells] == [huge, 7, 1.25]
    assert isinstance(cells[0].value, int)


def test_finite_extreme_float_is_preserved():
    cell = _cell(lambda molecule: np.finfo(np.float64).max)
    assert cell.status is DescriptorResultStatus.CALCULATED
    assert cell.value == np.finfo(np.float64).max


@pytest.mark.skipif(
    rdBase.rdkitVersion != "2026.03.2",
    reason="Provider-specific evidence requires RDKit 2026.03.2",
)
def test_direct_rdkit_empty_charge_initializers():
    assert rdBase.rdkitVersion == "2026.03.2"
    empty = Chem.MolFromSmiles("")

    assert empty is not None
    assert empty.GetNumAtoms() == 0
    assert Descriptors.MinPartialCharge(Chem.Mol(empty)) == 500.0
    assert Descriptors.MaxPartialCharge(Chem.Mol(empty)) == -500.0
    assert Descriptors.MinAbsPartialCharge(Chem.Mol(empty)) == 500.0
    assert Descriptors.MaxAbsPartialCharge(Chem.Mol(empty)) == 500.0


@pytest.mark.parametrize("value", [-999.0, 500.0, -500.0])
def test_finite_provider_sentinel_remains_a_calculated_value(value):
    cell = _cell(lambda molecule: value)

    assert cell.status is DescriptorResultStatus.CALCULATED
    assert cell.value == value
    assert cell.invocation_attempted is True


def test_parameters_are_explicit_fresh_and_defaults_are_provider_owned():
    observed = []

    def calculator(molecule, scale=2, options=None):
        observed.append((scale, options))
        if options is not None:
            options["items"].append("mutated")
        return scale

    definition = _definition(
        "parameterized", calculator, parameters=("scale", "options")
    )
    catalog = DescriptorCatalog((definition,))
    engine = DescriptorEngine(catalog)
    default = _profile("parameterized", identifier="default")
    explicit = _profile(
        DescriptorRequest.create(
            "parameterized", {"scale": 5, "options": {"items": ["original"]}}
        ),
        identifier="explicit",
    )

    assert engine.calculate_molecule("a", "CCO", default).descriptors[0].value == 2
    first = engine.calculate_molecule("b", "CCO", explicit).descriptors[0]
    second = engine.calculate_molecule("c", "CCO", explicit).descriptors[0]

    assert first.value == second.value == 5
    assert observed == [
        (2, None),
        (5, {"items": ["original", "mutated"]}),
        (5, {"items": ["original", "mutated"]}),
    ]
    assert first.to_dict()["parameters"] == {
        "options": {"items": ["original"]},
        "scale": 5,
    }
    evidence = first.to_dict()["provider_parameter_evidence"]
    assert evidence["known_defaults"] == {"options": None, "scale": 2}
    assert evidence["defaults_injected"] is False
    assert evidence["contract_status"] == "signature_observed"


def test_provider_defaults_are_evidence_separate_from_actual_overrides():
    def calculator(molecule, scale=2):
        return scale

    definition = _definition("defaulted", calculator, parameters=("scale",))
    engine = DescriptorEngine(DescriptorCatalog((definition,)))
    omitted = engine.calculate_molecule(
        "omitted", "CCO", _profile("defaulted", identifier="omitted")
    )
    explicit = engine.calculate_molecule(
        "explicit",
        "CCO",
        _profile(
            DescriptorRequest.create("defaulted", {"scale": 5}),
            identifier="explicit",
        ),
    )

    omitted_context = omitted.to_dict()["execution_context"]["profile"][
        "descriptors"
    ][0]
    explicit_context = explicit.to_dict()["execution_context"]["profile"][
        "descriptors"
    ][0]
    assert omitted_context["parameter_overrides"] == {}
    assert explicit_context["parameter_overrides"] == {"scale": 5}
    assert omitted_context["provider_parameter_evidence"]["known_defaults"] == {
        "scale": 2
    }
    assert explicit_context["provider_parameter_evidence"]["known_defaults"] == {
        "scale": 2
    }
    assert omitted.descriptors[0].value == 2
    assert explicit.descriptors[0].value == 5


@pytest.mark.parametrize(
    ("default", "classification"),
    [
        (float("nan"), "nan"),
        (float("inf"), "positive_infinity"),
        (float("-inf"), "negative_infinity"),
    ],
)
def test_non_finite_provider_defaults_are_json_safe_nonoperative_evidence(
    default, classification
):
    observed = []

    def calculator(molecule, option=default):
        observed.append(option)
        return 7

    engine, profile = _one(calculator, parameters=("option",))
    result = engine.calculate_molecule("mol", "CCO", profile)
    document = result.to_dict()
    descriptor = document["execution_context"]["profile"]["descriptors"][0]
    evidence = descriptor["provider_parameter_evidence"]

    assert result.descriptors[0].status is DescriptorResultStatus.CALCULATED
    assert result.descriptors[0].value == 7
    assert len(observed) == 1
    assert descriptor["parameter_overrides"] == {}
    assert evidence["known_defaults"] == {}
    assert evidence["non_finite_defaults"] == {"option": classification}
    assert evidence["contract_status"] == "partially_inspected"
    assert evidence["defaults_injected"] is False
    json.dumps(document, allow_nan=False)


def test_runtime_error_during_signature_inspection_does_not_block_invocation():
    class RuntimeSignatureFailure:
        @property
        def __signature__(self):
            raise RuntimeError("signature fixture must remain non-operative")

        def __call__(self, molecule):
            return 9

    engine, profile = _one(RuntimeSignatureFailure())
    result = engine.calculate_molecule("mol", "CCO", profile)
    document = result.to_dict()
    evidence = document["execution_context"]["profile"]["descriptors"][0][
        "provider_parameter_evidence"
    ]

    assert result.descriptors[0].status is DescriptorResultStatus.CALCULATED
    assert result.descriptors[0].value == 9
    assert evidence["introspection_status"] == "uninspectable"
    assert evidence["introspection_error_type"] == "RuntimeError"
    assert evidence["contract_status"] == "unknown_uninspectable"
    json.dumps(document, allow_nan=False)


def test_opaque_and_uninspectable_provider_contracts_remain_explicit():
    opaque_default = object()

    def opaque(molecule, options=opaque_default):
        return 1

    class Uninspectable:
        __signature__ = "not-a-signature"

        def __call__(self, molecule):
            return 2

    with pytest.raises((TypeError, ValueError)) as signature_error:
        inspect.signature(Uninspectable())

    catalog = DescriptorCatalog(
        (
            _definition("opaque", opaque, parameters=("options",)),
            _definition("unknown", Uninspectable()),
        )
    )
    result = DescriptorEngine(catalog).calculate_molecule(
        "mol", "CCO", _profile("opaque", "unknown")
    )
    descriptors = result.to_dict()["execution_context"]["profile"]["descriptors"]

    assert descriptors[0]["provider_parameter_evidence"]["opaque_defaults"] == [
        "options"
    ]
    assert descriptors[0]["provider_parameter_evidence"]["contract_status"] == (
        "partially_inspected"
    )
    assert descriptors[1]["provider_parameter_evidence"] == {
        "introspection_status": "uninspectable",
        "contract_status": "unknown_uninspectable",
        "evidence_only": True,
        "defaults_injected": False,
        "molecule_argument": None,
        "known_defaults": {},
        "non_finite_defaults": {},
        "opaque_defaults": [],
        "required_extra_parameters": [],
        "variadic_parameters": [],
        "registered_parameter_names": [],
        "introspection_error_type": type(signature_error.value).__name__,
        "unresolved_required_overrides": [],
    }
    json.dumps(result.to_dict(), allow_nan=False)


def test_missing_required_provider_override_is_recorded_not_invented():
    def calculator(molecule, required):
        return required

    definition = _definition(
        "required", calculator, parameters=("required",)
    )
    result = DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
        "mol", "CCO", _profile("required")
    )
    cell = result.descriptors[0]
    evidence = cell.to_dict()["provider_parameter_evidence"]

    assert cell.status is DescriptorResultStatus.CALCULATION_ERROR
    assert cell.invocation_attempted is True
    assert evidence["required_extra_parameters"] == ["required"]
    assert evidence["unresolved_required_overrides"] == ["required"]
    assert evidence["contract_status"] == "unresolved_required_overrides"
    assert cell.to_dict()["parameter_overrides"] == {}


def test_new_registered_callable_needs_no_engine_dispatch_change():
    catalog = DescriptorCatalog((_definition("added_later", lambda mol: mol.GetNumAtoms()),))
    result = calculate_molecule(
        "ethanol", "CCO", _profile("added_later"), catalog
    )

    assert result.descriptors[0].value == 3


def test_each_descriptor_receives_an_isolated_molecule_copy():
    def mutating(molecule):
        molecule.SetProp("fixture", "changed")
        return molecule.GetNumAtoms()

    def observing(molecule):
        return int(molecule.HasProp("fixture"))

    catalog = DescriptorCatalog(
        (_definition("mutating", mutating), _definition("observing", observing))
    )
    result = DescriptorEngine(catalog).calculate_molecule(
        "ethanol", "CCO", _profile("mutating", "observing")
    )

    assert [cell.value for cell in result.descriptors] == [3, 0]


def test_input_conformers_are_removed_and_none_are_generated(monkeypatch):
    molecule = Chem.MolFromSmiles("CCO")
    molecule.AddConformer(Chem.Conformer(molecule.GetNumAtoms()))
    monkeypatch.setattr(
        Chem, "MolFromSmiles", lambda value, parser: Chem.Mol(molecule)
    )
    engine, profile = _one(lambda received: received.GetNumConformers())

    result = engine.calculate_molecule("ethanol", "CCO", profile)

    assert result.descriptors[0].value == 0
    assert molecule.GetNumConformers() == 1


def test_valid_cxsmiles_is_retained_but_embedded_conformer_is_removed():
    cxsmiles = "CCO |(0,0,;1,0,;2,0,)|"
    engine, profile = _one(lambda molecule: molecule.GetNumConformers())

    result = engine.calculate_molecule("cx", cxsmiles, profile)

    assert result.valid is True
    assert result.raw_smiles == cxsmiles
    assert result.canonical_isomeric_smiles == "CCO"
    assert result.descriptors[0].value == 0


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",
        "CCO |$;;OH$|",
        "CCO |$foo bar;;OH$|",
        "C[N+](C)(C)C",
        "CC(=O)[O-].[Na+]",
        "C[C@H](O)C(=O)O",
        "C[C@@H](O)C(=O)O",
    ],
)
def test_hddflyzer_input_grammar_accepts_supported_field_forms(smiles):
    engine, profile = _one(lambda molecule: molecule.GetNumAtoms())
    result = engine.calculate_molecule("valid", smiles, profile)

    assert result.valid is True
    assert result.raw_smiles == smiles
    assert result.canonical_isomeric_smiles is not None
    assert result.descriptors[0].status is DescriptorResultStatus.CALCULATED


def test_cxsmiles_labels_preserve_spaces_and_entity_escaped_characters():
    cxsmiles = (
        "CCO |$foo bar;semi&#59;colon;pipe&#124;dollar&#36;$|"
    )

    def label_count(molecule):
        labels = [
            atom.GetProp("atomLabel")
            for atom in molecule.GetAtoms()
            if atom.HasProp("atomLabel")
        ]
        assert labels == ["foo bar", "semi;colon", "pipe|dollar$"]
        return len(labels)

    engine, profile = _one(label_count)
    result = engine.calculate_molecule("labels", cxsmiles, profile)

    assert result.valid is True
    assert result.raw_smiles == cxsmiles
    assert result.canonical_isomeric_smiles == "CCO"
    assert result.descriptors[0].value == 3


def test_profile_order_and_alias_identity_are_preserved():
    first = _definition("first", lambda molecule: 1, aliases=("old_first",))
    second = _definition("second", lambda molecule: 2)
    result = DescriptorEngine(DescriptorCatalog((first, second))).calculate_molecule(
        "mol", "CCO", _profile("second", "old_first")
    )

    assert [cell.descriptor_id for cell in result.descriptors] == ["second", "first"]
    assert [cell.value for cell in result.descriptors] == [2, 1]


def test_duplicate_molecule_identifiers_are_rejected_before_calculation():
    engine, profile = _one(lambda molecule: 1)
    with pytest.raises(DuplicateMoleculeIdentifierError, match="Duplicate"):
        engine.calculate_batch(
            (MoleculeInput("same", "CCO"), MoleculeInput("same", "CCC")), profile
        )


def test_identical_structures_with_distinct_ids_remain_distinct_rows():
    engine, profile = _one(lambda molecule: molecule.GetNumAtoms())
    result = engine.calculate_batch(
        (MoleculeInput("first", "CCO"), MoleculeInput("second", "OCC")), profile
    )

    assert [item.identifier for item in result.molecules] == ["first", "second"]
    assert [item.raw_smiles for item in result.molecules] == ["CCO", "OCC"]
    assert [item.canonical_isomeric_smiles for item in result.molecules] == [
        "CCO",
        "CCO",
    ]


@pytest.mark.parametrize(
    ("smiles", "reason"),
    [
        (None, DescriptorReason.INVALID_SMILES_TYPE),
        (123, DescriptorReason.INVALID_SMILES_TYPE),
        ("", DescriptorReason.BLANK_SMILES),
        ("   ", DescriptorReason.BLANK_SMILES),
        ("C1CC", DescriptorReason.PARSE_FAILED),
        ("CCO garbage", DescriptorReason.MALFORMED_SMILES_FIELD),
        (
            "CCO |$;;$| garbage |$;;$|",
            DescriptorReason.MALFORMED_SMILES_FIELD,
        ),
        ("CCO |$;;$| |$;;$|", DescriptorReason.MALFORMED_SMILES_FIELD),
        ("CCO |$;;$|garbage|", DescriptorReason.MALFORMED_SMILES_FIELD),
        ("CCO |$;;$|C1CC|", DescriptorReason.MALFORMED_SMILES_FIELD),
        ("CCO |$;;OH$| payload", DescriptorReason.MALFORMED_SMILES_FIELD),
        ("CC O", DescriptorReason.MALFORMED_SMILES_FIELD),
        ("CCO\nC1CC", DescriptorReason.MALFORMED_SMILES_FIELD),
        ("CCO\tgarbage", DescriptorReason.MALFORMED_SMILES_FIELD),
    ],
)
def test_invalid_inputs_produce_fixed_invalid_molecule_cells(smiles, reason):
    calls = []
    engine, profile = _one(lambda molecule: calls.append(molecule) or 1)
    result = engine.calculate_molecule("invalid", smiles, profile)

    assert result.valid is False
    assert result.raw_smiles == (smiles if isinstance(smiles, str) else None)
    assert result.invalid_reason is reason
    assert result.canonical_isomeric_smiles is None
    assert result.descriptors[0].status is DescriptorResultStatus.INVALID_MOLECULE
    assert result.descriptors[0].reason is reason
    assert result.descriptors[0].value is None
    assert result.descriptors[0].invocation_attempted is False
    assert calls == []


def test_surrounding_ascii_spaces_are_accepted_without_changing_raw_input():
    engine, profile = _one(lambda molecule: molecule.GetNumAtoms())
    result = engine.calculate_molecule("spaced", "  CCO  ", profile)

    assert result.valid is True
    assert result.raw_smiles == "  CCO  "
    assert result.canonical_isomeric_smiles == "CCO"
    assert result.descriptors[0].value == 3


@pytest.mark.parametrize("mode", [ExecutionMode.STRICT, ExecutionMode.DIAGNOSTIC])
def test_zero_atom_molecule_is_invalid(monkeypatch, mode):
    calls = []
    monkeypatch.setattr(Chem, "MolFromSmiles", lambda value, parser: Chem.Mol())
    engine, profile = _one(lambda molecule: calls.append(molecule) or 1)

    result = engine.calculate_molecule("empty", "fixture", profile, mode=mode)
    cell = result.descriptors[0]

    assert result.valid is False
    assert result.invalid_reason is DescriptorReason.ZERO_ATOM_MOLECULE
    assert cell.status is DescriptorResultStatus.INVALID_MOLECULE
    assert cell.reason is DescriptorReason.ZERO_ATOM_MOLECULE
    assert cell.value is None
    assert cell.invocation_attempted is False
    assert calls == []


def test_sanitization_exception_is_invalid_molecule(monkeypatch):
    def fail(value, parser):
        raise ValueError("sanitize fixture")

    monkeypatch.setattr(Chem, "MolFromSmiles", fail)
    engine, profile = _one(lambda molecule: 1)
    result = engine.calculate_molecule("bad", "fixture", profile)

    assert result.invalid_reason is DescriptorReason.SANITIZATION_FAILED
    assert "ValueError" in result.invalid_detail


def test_invalid_molecule_precedes_descriptor_unavailability():
    definition = _definition(
        "missing",
        None,
        availability=AvailabilityStatus.UNAVAILABLE,
        support=SupportStatus.UNSUPPORTED,
    )
    result = DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
        "bad",
        "C1CC",
        _profile("missing", status=ProfileStatus.PROPOSED),
        mode="diagnostic",
    )

    assert result.descriptors[0].status is DescriptorResultStatus.INVALID_MOLECULE
    assert result.descriptors[0].reason is DescriptorReason.PARSE_FAILED


def test_standalone_invalid_results_preserve_requested_execution_policy():
    engine, profile = _one(lambda molecule: 1)
    strict = engine.calculate_molecule("bad", "C1CC", profile, mode="strict")
    diagnostic = engine.calculate_molecule(
        "bad", "C1CC", profile, mode="diagnostic"
    )

    assert strict.context.execution_mode is ExecutionMode.STRICT
    assert diagnostic.context.execution_mode is ExecutionMode.DIAGNOSTIC
    assert strict.context.canonical_sha256 != diagnostic.context.canonical_sha256
    assert strict.to_dict() != diagnostic.to_dict()
    assert strict.descriptors[0].invocation_attempted is False
    assert diagnostic.descriptors[0].invocation_attempted is False
    assert strict.descriptors[0].diagnostic_execution is False
    assert diagnostic.descriptors[0].diagnostic_execution is False


def test_blocked_cell_keeps_policy_separate_from_invocation_evidence():
    definition = _definition(
        "candidate",
        lambda molecule: 1,
        support=SupportStatus.CANDIDATE,
    )
    result = DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
        "mol",
        "CCO",
        _profile("candidate", status=ProfileStatus.PROPOSED),
        mode="diagnostic",
    )

    assert result.context.execution_mode is ExecutionMode.DIAGNOSTIC
    assert result.descriptors[0].status is DescriptorResultStatus.UNAVAILABLE
    assert result.descriptors[0].invocation_attempted is False
    assert result.descriptors[0].invocation_mode is None
    assert result.descriptors[0].diagnostic_execution is False


def test_empty_batch_is_explicit_and_has_fixed_zero_counts():
    engine, profile = _one(lambda molecule: 1)
    result = engine.calculate_batch((), profile)

    assert result.molecules == ()
    assert result.cell_count == 0
    assert result.status_counts == {
        status.value: 0 for status in DescriptorResultStatus
    }


def test_empty_profile_is_rejected_in_both_modes():
    catalog = DescriptorCatalog((_definition("unused", lambda molecule: 1),))
    empty = _profile(status=ProfileStatus.PROPOSED)
    engine = DescriptorEngine(catalog)

    with pytest.raises(DescriptorEngineError, match="no descriptors"):
        engine.calculate_batch((), empty, mode="diagnostic")
    with pytest.raises(UnsupportedProfileError, match="not executable"):
        engine.calculate_batch((), empty, mode="strict")


def test_batch_schema_counts_metadata_and_serialization_are_deterministic():
    catalog = DescriptorCatalog(
        (_definition("zero", lambda molecule: 0.0), _definition("one", lambda molecule: 1))
    )
    profile = _profile("zero", "one")
    inputs = (MoleculeInput("valid", "CCO"), MoleculeInput("invalid", "C1CC"))
    first = calculate_batch(inputs, profile, catalog)
    second = calculate_batch(inputs, profile, catalog)

    assert first.descriptor_ids == ("zero", "one")
    assert first.cell_count == 4
    assert first.status_counts["calculated"] == 2
    assert first.status_counts["invalid_molecule"] == 2
    assert first.calculated_zero_count == 1
    assert first.canonical_json() == second.canonical_json()
    assert first.canonical_sha256 == second.canonical_sha256
    document = json.loads(first.canonical_json())
    assert document["schema_version"] == "1.2"
    assert document["execution_context"]["schema_version"] == "1.2"
    assert document["execution_context_sha256"] == first.context.canonical_sha256
    assert document["profile"]["fingerprint"] == first.resolved_profile.fingerprint
    assert document["catalog"]["canonical_sha256"]
    assert document["environment"]["rdkit"]
    assert all(
        item.context is first.context for item in first.molecules
    )
    assert first.molecules[0].to_dict()["execution_context"] == document[
        "execution_context"
    ]
    assert document["molecules"][0]["execution_context_sha256"] == document[
        "execution_context_sha256"
    ]
    assert "execution_context" not in document["molecules"][0]


def test_strict_has_no_candidate_fallback_even_with_callable():
    calls = []
    definition = _definition(
        "candidate",
        lambda molecule: calls.append(molecule) or 1,
        provider="rdkit",
        support=SupportStatus.CANDIDATE,
    )
    engine = DescriptorEngine(DescriptorCatalog((definition,)))

    with pytest.raises(UnsupportedProfileError, match="support=candidate"):
        engine.calculate_molecule("mol", "CCO", _profile("candidate"))
    assert calls == []


def test_strict_rejects_conformer_descriptor_even_if_misconfigured_supported():
    definition = _definition(
        "three_d",
        lambda molecule: 1,
        requirements=(),
        dimensionality=Dimensionality.THREE_D,
    )
    with pytest.raises(DescriptorEngineError, match="dimensionality=1d_2d"):
        DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
            "mol", "CCO", _profile("three_d")
        )


def test_result_cell_preserves_configuration_and_provenance_fields():
    definition = replace(
        _definition("fixture", lambda molecule: 1),
        metadata_pending=("domain",),
    )
    result = DescriptorEngine(DescriptorCatalog((definition,))).calculate_molecule(
        "mol", "CCO", _profile("fixture")
    )
    document = result.descriptors[0].to_dict()

    assert document["descriptor_id"] == "fixture"
    assert document["provider_version"] == "test-1"
    assert document["implementation_reference"].endswith(":fixture")
    assert document["catalog_state"]["metadata_pending"] == ["domain"]
