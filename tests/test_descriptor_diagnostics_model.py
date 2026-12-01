# SPDX-License-Identifier: LGPL-3.0-or-later

"""Tests for the minimum immutable descriptor diagnostic evidence model."""

import json
from dataclasses import FrozenInstanceError, dataclass

import pytest

from hddflyzer.chem.descriptors.descriptor_diagnostics import (
    CellEvidence,
    DiagnosticRule,
    EvidenceStatus,
    ProbeObservation,
    ProbeObservationKind,
    RuleEvaluation,
)
from hddflyzer.chem.descriptors.engine import (
    DescriptorReason,
    DescriptorResult,
    DescriptorResultStatus,
    ExecutionMode,
)


@dataclass(frozen=True)
class _SyntheticParameterEvidence:
    required_extra_parameters: tuple[str, ...] = ()

    def to_execution_dict(self, registered_parameter_names):
        return {
            "introspection_status": "synthetic",
            "contract_status": "synthetic_fixture",
            "registered_parameter_names": list(registered_parameter_names),
        }


def _result() -> DescriptorResult:
    return DescriptorResult(
        descriptor_id="fixture_descriptor",
        output_name="fixture_output",
        provider="fixture",
        provider_version="1.0",
        definition_version="2",
        implementation_reference="tests:fixture_descriptor",
        parameters=(("scale", 2),),
        provider_parameter_evidence=_SyntheticParameterEvidence(),
        registered_parameter_names=("scale",),
        availability="available",
        support_status="candidate",
        implementation_status="structurally_verified",
        scientific_status="not_reviewed",
        metadata_pending=("scientific_validation",),
        status=DescriptorResultStatus.CALCULATED,
        reason=DescriptorReason.CALCULATED,
        value=0.0,
        invocation_attempted=True,
        invocation_mode=ExecutionMode.DIAGNOSTIC,
        diagnostic_execution=True,
    )


def _evaluation(
    rule_id="rule-a", status=EvidenceStatus.NOT_EVALUATED
) -> RuleEvaluation:
    return RuleEvaluation(
        rule_id=rule_id,
        rule_revision="1",
        evidence_status=status,
        reason="Synthetic evidence reason.",
    )


def _cell(*evaluations: RuleEvaluation) -> CellEvidence:
    return CellEvidence(
        molecule_id="mol-1",
        molecule_position=2,
        descriptor_position=4,
        descriptor_result=_result(),
        execution_context_sha256="a" * 64,
        engine_batch_sha256="b" * 64,
        rule_evaluations=tuple(evaluations),
    )


def test_evidence_status_has_exact_contract_values():
    assert [status.value for status in EvidenceStatus] == [
        "not_evaluated",
        "not_triggered",
        "suspected",
        "confirmed",
        "unresolved",
    ]


def test_records_are_frozen_and_rule_fields_are_immutable_tuples():
    rule = DiagnosticRule(
        rule_id="rule-a",
        revision="1",
        descriptor_ids=("A", "B"),
        provider="fixture",
        provider_version="1.0",
        implementation_references=("fixture:a", "fixture:b"),
        required_configuration=("mode=diagnostic",),
        preconditions=("molecule parsed",),
    )

    assert isinstance(rule.descriptor_ids, tuple)
    assert isinstance(rule.implementation_references, tuple)
    assert isinstance(_evaluation().causal_observations, tuple)
    assert isinstance(_cell().rule_evaluations, tuple)
    with pytest.raises(FrozenInstanceError):
        rule.rule_id = "changed"
    with pytest.raises(FrozenInstanceError):
        _evaluation().reason = "changed"
    with pytest.raises(FrozenInstanceError):
        _cell().molecule_position = 3
    with pytest.raises(FrozenInstanceError):
        ProbeObservation(0, 6, ProbeObservationKind.FINITE, 0.0).value = 1.0


def test_empty_rule_tuple_means_no_coverage_and_preserves_original_cell():
    cell = _cell()
    payload = cell.to_dict()

    assert cell.rule_evaluations == ()
    assert payload["rule_evaluations"] == []
    assert cell.molecule_position == 2
    assert cell.descriptor_position == 4
    assert cell.descriptor_result.status is DescriptorResultStatus.CALCULATED
    assert payload["descriptor_result"] == cell.descriptor_result.to_dict()
    assert payload["descriptor_result"]["descriptor_id"] == "fixture_descriptor"
    assert payload["descriptor_result"]["definition_version"] == "2"
    assert payload["descriptor_result"]["provider"] == "fixture"
    assert payload["descriptor_result"]["parameter_overrides"] == {"scale": 2}
    assert payload["descriptor_result"]["value"] == 0.0
    assert payload["descriptor_result"]["status"] == "calculated"
    assert payload["descriptor_result"]["reason"] == "calculated"
    assert payload["descriptor_result"]["invocation"] == {
        "attempted": True,
        "mode": "diagnostic",
    }


def test_calculated_result_and_confirmed_evidence_are_independent():
    evaluation = RuleEvaluation(
        rule_id="symptom-rule",
        rule_revision="3",
        evidence_status=EvidenceStatus.CONFIRMED,
        reason="The symptom was reproduced twice.",
        category="numerical_symptom",
        symptom="unstable finite value",
        causal_observations=("The symptom is confirmed within this fixture.",),
        limitations=("The underlying cause remains unknown.",),
    )
    cell = _cell(evaluation)

    assert cell.descriptor_result.status is DescriptorResultStatus.CALCULATED
    assert cell.rule_evaluations[0].evidence_status is EvidenceStatus.CONFIRMED
    assert "unknown" in cell.rule_evaluations[0].limitations[0]


def test_rule_evaluations_preserve_distinct_order_and_shared_probe_links():
    first = RuleEvaluation(
        rule_id="rule-a",
        rule_revision="1",
        evidence_status=EvidenceStatus.SUSPECTED,
        reason="Specific hypothesis lacks corroboration.",
        shared_probe_id="probe-7",
    )
    second = RuleEvaluation(
        rule_id="rule-b",
        rule_revision="4",
        evidence_status=EvidenceStatus.UNRESOLVED,
        reason="Attempted evaluation did not resolve the finding.",
        shared_probe_id="probe-7",
    )
    cell = _cell(first, second)

    assert cell.molecule_position == 2
    assert cell.descriptor_position == 4
    assert cell.rule_evaluations == (first, second)
    assert [item["rule_id"] for item in cell.to_dict()["rule_evaluations"]] == [
        "rule-a",
        "rule-b",
    ]


@pytest.mark.parametrize(
    ("kind", "value", "error_detail"),
    [
        (ProbeObservationKind.FINITE, -0.25, None),
        (ProbeObservationKind.NAN, None, None),
        (ProbeObservationKind.POSITIVE_INFINITY, None, None),
        (ProbeObservationKind.NEGATIVE_INFINITY, None, None),
        (ProbeObservationKind.MISSING, None, None),
        (ProbeObservationKind.ERROR, None, "synthetic probe failure"),
    ],
)
def test_probe_categories_are_distinct_and_strict_json_safe(
    kind, value, error_detail
):
    observation = ProbeObservation(3, 8, kind, value, error_detail)
    payload = observation.to_dict()

    assert payload["kind"] == kind.value
    assert payload["value"] == value
    assert payload["error_detail"] == error_detail
    json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 6, ProbeObservationKind.FINITE, None, None),
        (0, 6, ProbeObservationKind.FINITE, float("nan"), None),
        (0, 6, ProbeObservationKind.FINITE, float("inf"), None),
        (0, 6, ProbeObservationKind.NAN, 1.0, None),
        (0, 6, ProbeObservationKind.MISSING, None, "not allowed"),
        (0, 6, ProbeObservationKind.ERROR, None, None),
        (0, 6, ProbeObservationKind.ERROR, 1.0, "failure"),
    ],
)
def test_inconsistent_probe_values_are_rejected(arguments):
    with pytest.raises(ValueError):
        ProbeObservation(*arguments)


def test_all_record_payloads_are_strict_json_compatible():
    rule = DiagnosticRule(
        "rule-a",
        "1",
        ("fixture_descriptor",),
        "fixture",
        None,
        ("tests:fixture_descriptor",),
        ("mode=diagnostic",),
        ("molecule parsed",),
    )
    evaluation = _evaluation(status=EvidenceStatus.NOT_TRIGGERED)
    records = [
        rule,
        evaluation,
        _cell(evaluation),
        ProbeObservation(0, 6, ProbeObservationKind.FINITE, 1.5),
    ]

    for record in records:
        json.dumps(record.to_dict(), allow_nan=False)


@pytest.mark.parametrize("position_field", ["molecule_position", "descriptor_position"])
def test_cell_positions_reject_negative_indices(position_field):
    arguments = {
        "molecule_id": "mol-1",
        "molecule_position": 0,
        "descriptor_position": 0,
        "descriptor_result": _result(),
        "execution_context_sha256": "a" * 64,
        "engine_batch_sha256": "b" * 64,
    }
    arguments[position_field] = -1

    with pytest.raises(ValueError, match=position_field):
        CellEvidence(**arguments)
