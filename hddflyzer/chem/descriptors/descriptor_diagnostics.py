# SPDX-License-Identifier: LGPL-3.0-or-later

"""Immutable internal evidence records for descriptor diagnostics."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import platform
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from types import FunctionType

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors, rdPartialCharges

from .engine import (
    BatchResult,
    DescriptorEngine,
    DescriptorResult,
    DescriptorResultStatus,
    ExecutionMode,
    MoleculeInput,
    _parse_molecule,
)
from .providers import build_safe_rdkit_registry


class EvidenceStatus(str, Enum):
    """Outcome of evaluating one diagnostic rule for one descriptor cell."""

    NOT_EVALUATED = "not_evaluated"
    NOT_TRIGGERED = "not_triggered"
    SUSPECTED = "suspected"
    CONFIRMED = "confirmed"
    UNRESOLVED = "unresolved"


class ProbeObservationKind(str, Enum):
    """JSON-safe category for one ordered atom-level probe observation."""

    FINITE = "finite"
    NAN = "nan"
    POSITIVE_INFINITY = "positive_infinity"
    NEGATIVE_INFINITY = "negative_infinity"
    MISSING = "missing"
    ERROR = "error"


@dataclass(frozen=True)
class DiagnosticRule:
    """Immutable provenance and prerequisites for a diagnostic rule."""

    rule_id: str
    revision: str
    descriptor_ids: tuple[str, ...]
    provider: str
    provider_version: str | None
    implementation_references: tuple[str, ...] = ()
    required_configuration: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "revision": self.revision,
            "descriptor_ids": list(self.descriptor_ids),
            "provider": self.provider,
            "provider_version": self.provider_version,
            "implementation_references": list(self.implementation_references),
            "required_configuration": list(self.required_configuration),
            "preconditions": list(self.preconditions),
        }


@dataclass(frozen=True)
class RuleEvaluation:
    """Ordered evidence produced by one rule evaluation for one cell."""

    rule_id: str
    rule_revision: str
    evidence_status: EvidenceStatus
    reason: str
    category: str | None = None
    symptom: str | None = None
    causal_observations: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    shared_probe_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "rule_revision": self.rule_revision,
            "evidence_status": self.evidence_status.value,
            "reason": self.reason,
            "category": self.category,
            "symptom": self.symptom,
            "causal_observations": list(self.causal_observations),
            "limitations": list(self.limitations),
            "shared_probe_id": self.shared_probe_id,
        }


@dataclass(frozen=True)
class CellEvidence:
    """Diagnostic evidence linked to one existing engine result cell."""

    molecule_id: str
    molecule_position: int
    descriptor_position: int
    descriptor_result: DescriptorResult
    execution_context_sha256: str
    engine_batch_sha256: str
    rule_evaluations: tuple[RuleEvaluation, ...] = ()

    def __post_init__(self) -> None:
        if self.molecule_position < 0:
            raise ValueError("molecule_position must be zero-based and non-negative")
        if self.descriptor_position < 0:
            raise ValueError("descriptor_position must be zero-based and non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "molecule_id": self.molecule_id,
            "molecule_position": self.molecule_position,
            "descriptor_position": self.descriptor_position,
            "descriptor_result": self.descriptor_result.to_dict(),
            "execution_context_sha256": self.execution_context_sha256,
            "engine_batch_sha256": self.engine_batch_sha256,
            "rule_evaluations": [
                evaluation.to_dict() for evaluation in self.rule_evaluations
            ],
        }


@dataclass(frozen=True)
class ProbeObservation:
    """One categorical, JSON-safe observation at an ordered atom position."""

    atom_position: int
    atomic_number: int
    kind: ProbeObservationKind
    value: int | float | None = None
    error_detail: str | None = None

    def __post_init__(self) -> None:
        if self.atom_position < 0:
            raise ValueError("atom_position must be zero-based and non-negative")
        if self.atomic_number < 0:
            raise ValueError("atomic_number must be non-negative")

        if self.kind is ProbeObservationKind.FINITE:
            if (
                isinstance(self.value, bool)
                or not isinstance(self.value, (int, float))
                or not math.isfinite(self.value)
            ):
                raise ValueError("finite observations require a finite numeric value")
            if self.error_detail is not None:
                raise ValueError("finite observations cannot include error_detail")
            return

        if self.value is not None:
            raise ValueError("only finite observations may include a value")
        if self.kind is ProbeObservationKind.ERROR:
            if not isinstance(self.error_detail, str) or not self.error_detail.strip():
                raise ValueError("error observations require non-empty error_detail")
        elif self.error_detail is not None:
            raise ValueError("only error observations may include error_detail")

    def to_dict(self) -> dict[str, object]:
        return {
            "atom_position": self.atom_position,
            "atomic_number": self.atomic_number,
            "kind": self.kind.value,
            "value": self.value,
            "error_detail": self.error_detail,
        }


_CHARGE_DESCRIPTOR_IDS = (
    "MinPartialCharge",
    "MaxPartialCharge",
    "MinAbsPartialCharge",
    "MaxAbsPartialCharge",
)
_RULE_ID = "D06-CHG-01"
_RULE_REVISION = "1"
_ACCREDITED_RDKIT_VERSION = "2026.03.2"
_CHARGE_SOURCE_SHA256 = {
    "_ChargeDescriptors": "7a035699a5ec5b37a56087d6d0028afe8e0a1ac623bde8bbd6dd81a4041cf37a",
    "MinPartialCharge": "40512ae48b00cba329ed3643c579b9a046f94d309932bca7453628f68bd32bd4",
    "MaxPartialCharge": "a28440b7f300ecfee6b8715a062d27ece4355703478a7bbd049e026c277b09b3",
    "MinAbsPartialCharge": "696591952721771c332df94d7859db7f04b923a08d872bd30d4d307c3dbe9662",
    "MaxAbsPartialCharge": "518b1776c5242320144fb148effc946078a87e39b12eabb225e1bdba520f0204",
}
_PROBE_POLICY = (
    "Fresh copy of the HDDFlyzer-parsed molecule; one ordinary "
    "ComputeGasteigerCharges(mol) call; atom traversal order preserved; "
    "sequential RDKit _ChargeDescriptors extrema replayed exactly"
)


PARTIAL_CHARGE_RULE = DiagnosticRule(
    rule_id=_RULE_ID,
    revision=_RULE_REVISION,
    descriptor_ids=_CHARGE_DESCRIPTOR_IDS,
    provider="rdkit",
    provider_version=_ACCREDITED_RDKIT_VERSION,
    implementation_references=tuple(
        f"rdkit.Chem.Descriptors.descList:{descriptor_id}"
        for descriptor_id in _CHARGE_DESCRIPTOR_IDS
    ),
    required_configuration=(
        "definition_version=1",
        "no registered parameters or parameter overrides",
        "wrapper and aggregate signature (mol, force=False)",
        "ComputeGasteigerCharges defaults nIter=12 and throwOnParamFailure=False",
        "ordinary ComputeGasteigerCharges(mol) invocation",
    ),
    preconditions=(
        "RDKit 2026.03.2",
        "accredited registry, wrapper, aggregate and Gasteiger bindings",
        "five accredited inspect.getsource UTF-8 SHA-256 values",
    ),
)


@dataclass(frozen=True)
class ReplayValue:
    """JSON-safe replay value for one accredited aggregate output."""

    descriptor_id: str
    kind: ProbeObservationKind
    value: int | float | None = None

    def __post_init__(self) -> None:
        allowed_nonfinite = {
            ProbeObservationKind.NAN,
            ProbeObservationKind.POSITIVE_INFINITY,
            ProbeObservationKind.NEGATIVE_INFINITY,
        }
        if self.kind is ProbeObservationKind.FINITE:
            if (
                isinstance(self.value, bool)
                or not isinstance(self.value, (int, float))
                or not math.isfinite(self.value)
            ):
                raise ValueError("finite replay values require a finite number")
        elif self.kind in allowed_nonfinite:
            if self.value is not None:
                raise ValueError("nonfinite replay values cannot retain raw values")
        else:
            raise ValueError("replay values must be finite or categorically nonfinite")

    def to_dict(self) -> dict[str, object]:
        return {
            "descriptor_id": self.descriptor_id,
            "kind": self.kind.value,
            "value": self.value,
        }


@dataclass(frozen=True)
class SharedChargeProbe:
    """One molecule-level probe shared by selected accredited rule members."""

    probe_id: str
    molecule_position: int
    molecule_id: str
    policy: str
    observations: tuple[ProbeObservation, ...]
    replay_values: tuple[ReplayValue, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "probe_id": self.probe_id,
            "molecule_position": self.molecule_position,
            "molecule_id": self.molecule_id,
            "policy": self.policy,
            "observations": [item.to_dict() for item in self.observations],
            "replay_values": [item.to_dict() for item in self.replay_values],
            "error": self.error,
        }


def _source_sha256(value: Callable[..., object]) -> str:
    source = inspect.getsource(value).encode("utf-8")
    return hashlib.sha256(source).hexdigest()


def _verify_partial_charge_provider() -> tuple[dict[str, object] | None, str | None]:
    if rdBase.rdkitVersion != _ACCREDITED_RDKIT_VERSION:
        return None, (
            f"RDKit version {rdBase.rdkitVersion!r} is not accredited; "
            f"expected {_ACCREDITED_RDKIT_VERSION!r}"
        )

    registry, problems = build_safe_rdkit_registry()
    wrappers: dict[str, FunctionType] = {}
    for descriptor_id in _CHARGE_DESCRIPTOR_IDS:
        if descriptor_id in problems:
            return None, f"Registry binding is ambiguous for {descriptor_id}: {problems[descriptor_id]}"
        wrapper = getattr(Descriptors, descriptor_id, None)
        if registry.get(descriptor_id) is not wrapper:
            return None, f"Registry callable identity is unverified for {descriptor_id}"
        if not inspect.isfunction(wrapper):
            return None, f"Wrapper signature is unverified for {descriptor_id}: TypeError"
        try:
            signature = str(inspect.signature(wrapper))
        except (TypeError, ValueError) as exc:
            return None, f"Wrapper signature is unverified for {descriptor_id}: {type(exc).__name__}"
        if signature != "(mol, force=False)":
            return None, f"Wrapper signature differs for {descriptor_id}: {signature}"
        wrappers[descriptor_id] = wrapper

    aggregate_candidate: object = getattr(Descriptors, "_ChargeDescriptors", None)
    if not inspect.isfunction(aggregate_candidate):
        return None, "Aggregate signature is unverified: TypeError"
    aggregate = aggregate_candidate
    try:
        aggregate_signature = str(inspect.signature(aggregate))
    except (TypeError, ValueError) as exc:
        return None, f"Aggregate signature is unverified: {type(exc).__name__}"
    if aggregate_signature != "(mol, force=False)":
        return None, f"Aggregate signature differs: {aggregate_signature}"

    for descriptor_id in _CHARGE_DESCRIPTOR_IDS:
        wrapper = wrappers[descriptor_id]
        if wrapper.__globals__.get("_ChargeDescriptors") is not aggregate:
            return None, f"Wrapper aggregate binding differs for {descriptor_id}"
    partial_charge_module = aggregate.__globals__.get("rdPartialCharges")
    if (
        partial_charge_module is None
        or getattr(partial_charge_module, "ComputeGasteigerCharges", None)
        is not rdPartialCharges.ComputeGasteigerCharges
    ):
        return None, "Aggregate Gasteiger binding differs from the accredited provider"

    for name, expected in _CHARGE_SOURCE_SHA256.items():
        implementation = (
            aggregate if name == "_ChargeDescriptors" else wrappers[name]
        )
        try:
            observed = _source_sha256(implementation)
        except (OSError, TypeError) as exc:
            return None, f"Source is unverified for {name}: {type(exc).__name__}"
        if observed != expected:
            return None, f"Source SHA-256 differs for {name}"

    documentation = rdPartialCharges.ComputeGasteigerCharges.__doc__ or ""
    if "nIter=12" not in documentation:
        return None, "Documented Gasteiger default nIter=12 is unverified"
    if "throwOnParamFailure=False" not in documentation:
        return None, "Documented Gasteiger default throwOnParamFailure=False is unverified"
    return registry, None


def _verify_resolved_member(item, registry: dict[str, object]) -> str | None:
    definition = item.definition
    descriptor_id = definition.identifier
    expected_reference = f"rdkit.Chem.Descriptors.descList:{descriptor_id}"
    checks = (
        (definition.output_name == descriptor_id, "output identity"),
        (definition.provider == "rdkit", "provider"),
        (definition.provider_version == _ACCREDITED_RDKIT_VERSION, "provider version"),
        (definition.definition_version == "1", "definition version"),
        (definition.implementation_reference == expected_reference, "implementation reference"),
        (definition.parameter_names == (), "registered parameters"),
        (item.parameters == (), "parameter overrides"),
        (definition.calculator is registry.get(descriptor_id), "resolved callable identity"),
        (definition.calculator is getattr(Descriptors, descriptor_id, None), "wrapper identity"),
    )
    for matches, label in checks:
        if not matches:
            return f"Unverified {label} for {descriptor_id}"
    return None


def _classify_number(value: float) -> tuple[ProbeObservationKind, float | None]:
    if math.isnan(value):
        return ProbeObservationKind.NAN, None
    if math.isinf(value):
        kind = (
            ProbeObservationKind.POSITIVE_INFINITY
            if value > 0
            else ProbeObservationKind.NEGATIVE_INFINITY
        )
        return kind, None
    return ProbeObservationKind.FINITE, value


def _replay_values(charges: tuple[float, ...]) -> tuple[ReplayValue, ...]:
    lo = 500.0
    hi = -500.0
    for charge in charges:
        lo = min(charge, lo)
        hi = max(charge, hi)
    values = {
        "MinPartialCharge": lo,
        "MaxPartialCharge": hi,
        "MinAbsPartialCharge": min(abs(lo), abs(hi)),
        "MaxAbsPartialCharge": max(abs(lo), abs(hi)),
    }
    replay = []
    for descriptor_id in _CHARGE_DESCRIPTOR_IDS:
        kind, finite = _classify_number(values[descriptor_id])
        replay.append(ReplayValue(descriptor_id, kind, finite))
    return tuple(replay)


def _probe_partial_charges(
    molecule: Chem.Mol,
    *,
    probe_id: str,
    molecule_position: int,
    molecule_id: str,
) -> SharedChargeProbe:
    observations = []
    charges = []
    try:
        rdPartialCharges.ComputeGasteigerCharges(molecule)
    except Exception as exc:  # noqa: BLE001
        return SharedChargeProbe(
            probe_id,
            molecule_position,
            molecule_id,
            _PROBE_POLICY,
            (),
            error=f"{type(exc).__name__}: {exc}",
        )

    for atom_position, atom in enumerate(molecule.GetAtoms()):
        atomic_number = atom.GetAtomicNum()
        if not atom.HasProp("_GasteigerCharge"):
            observations.append(
                ProbeObservation(
                    atom_position,
                    atomic_number,
                    ProbeObservationKind.MISSING,
                )
            )
            continue
        try:
            charge = float(atom.GetProp("_GasteigerCharge"))
        except Exception as exc:  # noqa: BLE001
            observations.append(
                ProbeObservation(
                    atom_position,
                    atomic_number,
                    ProbeObservationKind.ERROR,
                    error_detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        kind, finite = _classify_number(charge)
        observations.append(
            ProbeObservation(atom_position, atomic_number, kind, finite)
        )
        charges.append(charge)

    complete = (
        len(observations) == molecule.GetNumAtoms()
        and len(charges) == molecule.GetNumAtoms()
    )
    if not complete:
        return SharedChargeProbe(
            probe_id,
            molecule_position,
            molecule_id,
            _PROBE_POLICY,
            tuple(observations),
            error="Probe did not produce a numeric charge for every atom",
        )
    return SharedChargeProbe(
        probe_id,
        molecule_position,
        molecule_id,
        _PROBE_POLICY,
        tuple(observations),
        _replay_values(tuple(charges)),
    )


def _metadata_mismatch(parsed, result) -> str | None:
    if parsed.molecule is None:
        return "Literal input could not be reparsed under the engine policy"
    observed = (
        parsed.raw_smiles,
        parsed.raw_input_type,
        parsed.canonical_smiles,
        parsed.molecule.GetNumAtoms(),
        len(Chem.GetMolFrags(parsed.molecule)),
        Chem.GetFormalCharge(parsed.molecule),
    )
    expected = (
        result.raw_smiles,
        result.raw_input_type,
        result.canonical_isomeric_smiles,
        result.atom_count,
        result.fragment_count,
        result.formal_charge,
    )
    if observed != expected:
        return "Reparsed raw/canonical or molecular metadata differs from the engine result"
    return None


def _not_evaluated(reason: str) -> RuleEvaluation:
    return RuleEvaluation(
        _RULE_ID,
        _RULE_REVISION,
        EvidenceStatus.NOT_EVALUATED,
        reason,
        limitations=("No auxiliary partial-charge probe was run.",),
    )


def _unresolved(reason: str, probe_id: str | None = None) -> RuleEvaluation:
    return RuleEvaluation(
        _RULE_ID,
        _RULE_REVISION,
        EvidenceStatus.UNRESOLVED,
        reason,
        limitations=("The diagnostic attempt did not resolve this cell.",),
        shared_probe_id=probe_id,
    )


def _evaluate_charge_cell(
    cell: DescriptorResult, probe: SharedChargeProbe
) -> RuleEvaluation:
    if probe.error is not None or len(probe.replay_values) != 4:
        return _unresolved(
            probe.error or "Partial-charge probe was incomplete",
            probe.probe_id,
        )
    replay = next(
        item for item in probe.replay_values if item.descriptor_id == cell.descriptor_id
    )
    nonfinite_intermediates = any(
        item.kind is not ProbeObservationKind.FINITE for item in probe.observations
    )
    if replay.kind is ProbeObservationKind.FINITE:
        matches = (
            cell.status is DescriptorResultStatus.CALCULATED
            and isinstance(cell.value, (int, float))
            and not isinstance(cell.value, bool)
            and math.isfinite(cell.value)
            and cell.value == replay.value
        )
    else:
        matches = cell.status is DescriptorResultStatus.NON_FINITE

    if not matches:
        return RuleEvaluation(
            _RULE_ID,
            _RULE_REVISION,
            EvidenceStatus.UNRESOLVED,
            "Original engine result does not exactly match the accredited sequential replay.",
            category="scalar_replay_mismatch",
            causal_observations=(f"Replay category: {replay.kind.value}.",),
            limitations=("No tolerance, replacement, or fallback value was used.",),
            shared_probe_id=probe.probe_id,
        )
    if not nonfinite_intermediates:
        return RuleEvaluation(
            _RULE_ID,
            _RULE_REVISION,
            EvidenceStatus.NOT_TRIGGERED,
            "A complete finite charge vector exactly reproduced the finite engine scalar.",
            category="complete_finite_vector",
            limitations=("Not triggered is not scientific approval.",),
            shared_probe_id=probe.probe_id,
        )

    finite_result = replay.kind is ProbeObservationKind.FINITE
    category = (
        "finite_result_with_nonfinite_intermediates"
        if finite_result
        else "nonfinite_result_with_nonfinite_intermediates"
    )
    symptom = (
        "A finite scalar was reproduced from a sequence containing nonfinite charges."
        if finite_result
        else "A nonfinite scalar status was reproduced from a sequence containing nonfinite charges."
    )
    return RuleEvaluation(
        _RULE_ID,
        _RULE_REVISION,
        EvidenceStatus.CONFIRMED,
        "The accredited sequential aggregation reproduced the observed scalar category exactly.",
        category=category,
        symptom=symptom,
        causal_observations=(
            "Sequential extrema aggregation was reproduced under the accredited policy.",
        ),
        limitations=(
            "The source and binding checks do not establish binary identity.",
            "No missing element parameters or deeper cause were inferred.",
        ),
        shared_probe_id=probe.probe_id,
    )


def _collect_partial_charge_diagnostics(
    batch: BatchResult,
    inputs: tuple[MoleculeInput, ...],
    execution_context_sha256: str,
    engine_batch_sha256: str,
) -> tuple[tuple[CellEvidence, ...], tuple[SharedChargeProbe, ...]]:
    """Collect D06-CHG-01 evidence from one existing diagnostic batch."""

    registry, provider_failure = _verify_partial_charge_provider()
    member_failures: dict[int, str | None] = {}
    for descriptor_position, item in enumerate(batch.resolved_profile.descriptors):
        if item.definition.identifier not in _CHARGE_DESCRIPTOR_IDS:
            continue
        if provider_failure is not None:
            member_failures[descriptor_position] = provider_failure
        else:
            assert registry is not None
            member_failures[descriptor_position] = _verify_resolved_member(
                item, registry
            )

    probes = []
    evidence = []
    for molecule_position, (molecule_input, molecule_result) in enumerate(
        zip(inputs, batch.molecules)
    ):
        eligible_positions = tuple(
            position
            for position, cell in enumerate(molecule_result.descriptors)
            if cell.descriptor_id in _CHARGE_DESCRIPTOR_IDS
            and member_failures.get(position) is None
            and cell.invocation_attempted
        )
        mismatch = None
        probe = None
        if eligible_positions:
            parsed = _parse_molecule(molecule_input.smiles)
            mismatch = _metadata_mismatch(parsed, molecule_result)
            if mismatch is None:
                probe = _probe_partial_charges(
                    Chem.Mol(parsed.molecule),
                    probe_id=f"{_RULE_ID}:probe:{molecule_position}",
                    molecule_position=molecule_position,
                    molecule_id=molecule_input.identifier,
                )
                probes.append(probe)

        for descriptor_position, cell in enumerate(molecule_result.descriptors):
            evaluations: tuple[RuleEvaluation, ...] = ()
            if cell.descriptor_id in _CHARGE_DESCRIPTOR_IDS:
                failure = member_failures.get(descriptor_position)
                if failure is not None:
                    evaluations = (_not_evaluated(failure),)
                elif not cell.invocation_attempted:
                    evaluations = (_not_evaluated("The original engine cell was not invoked."),)
                elif mismatch is not None:
                    evaluations = (_unresolved(mismatch),)
                else:
                    assert probe is not None
                    evaluations = (_evaluate_charge_cell(cell, probe),)
            evidence.append(
                CellEvidence(
                    molecule_id=molecule_result.identifier,
                    molecule_position=molecule_position,
                    descriptor_position=descriptor_position,
                    descriptor_result=cell,
                    execution_context_sha256=execution_context_sha256,
                    engine_batch_sha256=engine_batch_sha256,
                    rule_evaluations=evaluations,
                )
            )
    return tuple(evidence), tuple(probes)


def diagnose_partial_charge_descriptors(
    engine: DescriptorEngine,
    molecules: Iterable[MoleculeInput],
    profile,
) -> tuple[BatchResult, tuple[CellEvidence, ...], tuple[SharedChargeProbe, ...]]:
    """Run one diagnostic batch and collect D06-CHG-01 evidence internally."""

    inputs = tuple(molecules)
    batch = engine.calculate_batch(inputs, profile, mode=ExecutionMode.DIAGNOSTIC)
    execution_context_sha256 = batch.context.canonical_sha256
    engine_batch_sha256 = batch.canonical_sha256
    evidence, probes = _collect_partial_charge_diagnostics(
        batch,
        inputs,
        execution_context_sha256,
        engine_batch_sha256,
    )
    return batch, evidence, probes


_BCUT_DESCRIPTOR_IDS = (
    "BCUT2D_MWHI",
    "BCUT2D_MWLOW",
    "BCUT2D_CHGHI",
    "BCUT2D_CHGLO",
    "BCUT2D_LOGPHI",
    "BCUT2D_LOGPLOW",
    "BCUT2D_MRHI",
    "BCUT2D_MRLOW",
)
_BCUT_RULE_ID = "D06-BCUT-01"
_BCUT_RULE_REVISION = "1"
_BCUT_WRAPPER_SOURCE_SHA256 = (
    "cf2fad25e4f4acac566962badf68fba37b06d9aadd919f45bd0d003abe7b1dee"
)
_BCUT_CALL_DESC_SOURCE_SHA256 = (
    "40e62d0ef9b3ec146f4114446e4e1242c835b080e404225388c5de20baaf101b"
)
_BCUT_PROBE_POLICY = (
    "One ordinary rdMolDescriptors.BCUT2D fresh-copy vector call for an "
    "accredited invoked non-finite scalar configuration; on an explicit "
    "missing-Gasteiger ValueError only, one independent fresh-copy "
    "ComputeGasteigerCharges(mol, 12, True) contrast"
)
_MISSING_GASTEIGER_PATTERN = re.compile(
    r"No Gasteiger Partial Charge parameters for Element:\s*([^\s]+)\s+Mode:"
)


BCUT_RULE = DiagnosticRule(
    rule_id=_BCUT_RULE_ID,
    revision=_BCUT_RULE_REVISION,
    descriptor_ids=_BCUT_DESCRIPTOR_IDS,
    provider="rdkit",
    provider_version=_ACCREDITED_RDKIT_VERSION,
    implementation_references=tuple(
        "rdkit.Chem.Descriptors.descList:"
        f"{descriptor_id} -> rdkit.Chem.ChemUtils.DescriptorUtilities:"
        f"{descriptor_id}"
        for descriptor_id in _BCUT_DESCRIPTOR_IDS
    ),
    required_configuration=(
        "definition_version=1",
        "no registered parameters or parameter overrides",
        "wrapper default index matches vector index 0-7",
        "common VectorDescriptorWrapper owner with func_key=__BCUT2D",
        "ordinary rdMolDescriptors.BCUT2D(mol) vector overload",
        "strict contrast uses ComputeGasteigerCharges(mol, 12, True)",
    ),
    preconditions=(
        "RDKit 2026.03.2",
        "accredited safe-registry, wrapper, closure, owner and function bindings",
        "accredited scalar-wrapper and call_desc source SHA-256 values",
    ),
)


@dataclass(frozen=True)
class BCUTVectorComponent:
    """One JSON-safe component from an auxiliary BCUT vector call."""

    index: int
    descriptor_id: str
    kind: ProbeObservationKind
    value: int | float | None = None

    def __post_init__(self) -> None:
        allowed_nonfinite = {
            ProbeObservationKind.NAN,
            ProbeObservationKind.POSITIVE_INFINITY,
            ProbeObservationKind.NEGATIVE_INFINITY,
        }
        if self.index < 0:
            raise ValueError("BCUT component index must be non-negative")
        if self.kind is ProbeObservationKind.FINITE:
            if (
                isinstance(self.value, bool)
                or not isinstance(self.value, (int, float))
                or not math.isfinite(self.value)
            ):
                raise ValueError("finite BCUT components require a finite number")
        elif self.kind in allowed_nonfinite:
            if self.value is not None:
                raise ValueError("nonfinite BCUT components cannot retain raw values")
        else:
            raise ValueError("BCUT components must be finite or categorically nonfinite")

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "descriptor_id": self.descriptor_id,
            "kind": self.kind.value,
            "value": self.value,
        }


@dataclass(frozen=True)
class SharedBCUTProbe:
    """One input/configuration-specific BCUT vector and contrast probe."""

    probe_id: str
    molecule_position: int
    molecule_id: str
    policy: str
    selected_member_references: tuple[str, ...]
    components: tuple[BCUTVectorComponent, ...] = ()
    vector_error_type: str | None = None
    vector_error_message: str | None = None
    explicit_element: str | None = None
    contrast_attempted: bool = False
    contrast_error_type: str | None = None
    contrast_error_message: str | None = None
    contrast_element: str | None = None
    error: str | None = None
    limitations: tuple[str, ...] = (
        "Source and binding checks do not establish binary identity.",
        "Evidence is limited to this literal input and configuration.",
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "probe_id": self.probe_id,
            "molecule_position": self.molecule_position,
            "molecule_id": self.molecule_id,
            "policy": self.policy,
            "selected_member_references": list(self.selected_member_references),
            "components": [item.to_dict() for item in self.components],
            "vector_error": (
                {
                    "type": self.vector_error_type,
                    "message": self.vector_error_message,
                }
                if self.vector_error_type is not None
                else None
            ),
            "explicit_element": self.explicit_element,
            "contrast_attempted": self.contrast_attempted,
            "contrast_error": (
                {
                    "type": self.contrast_error_type,
                    "message": self.contrast_error_message,
                }
                if self.contrast_error_type is not None
                else None
            ),
            "contrast_element": self.contrast_element,
            "error": self.error,
            "limitations": list(self.limitations),
        }


def _has_accredited_bcut_vector_overload(documentation: str) -> bool:
    """Return whether documentation exposes an accredited list overload."""

    accredited_vector_overloads = (
        "BCUT2D( (rdkit.Chem.rdchem.Mol)mol) -> list",
        "BCUT2D( (Mol)mol) -> list",
    )
    return any(overload in documentation for overload in accredited_vector_overloads)


def _verify_bcut_provider() -> tuple[dict[str, object] | None, str | None]:
    if rdBase.rdkitVersion != _ACCREDITED_RDKIT_VERSION:
        return None, (
            f"RDKit version {rdBase.rdkitVersion!r} is not accredited; "
            f"expected {_ACCREDITED_RDKIT_VERSION!r}"
        )

    registry, problems = build_safe_rdkit_registry()
    owner = None
    for index, descriptor_id in enumerate(_BCUT_DESCRIPTOR_IDS):
        if descriptor_id in problems:
            return None, (
                f"Registry binding is ambiguous for {descriptor_id}: "
                f"{problems[descriptor_id]}"
            )
        wrapper = getattr(Descriptors, descriptor_id, None)
        if registry.get(descriptor_id) is not wrapper:
            return None, f"Registry callable identity is unverified for {descriptor_id}"
        if not inspect.isfunction(wrapper):
            return None, f"Wrapper is not a Python function for {descriptor_id}"
        try:
            signature = str(inspect.signature(wrapper))
        except (TypeError, ValueError) as exc:
            return None, (
                f"Wrapper signature is unverified for {descriptor_id}: "
                f"{type(exc).__name__}"
            )
        if signature != f"(mol, index={index})":
            return None, f"Wrapper index/signature differs for {descriptor_id}: {signature}"
        if wrapper.__defaults__ != (index,):
            return None, f"Wrapper default index differs for {descriptor_id}"
        closure = wrapper.__closure__ or ()
        if len(closure) != 1:
            return None, f"Wrapper closure is unverified for {descriptor_id}"
        wrapper_owner = closure[0].cell_contents
        if owner is None:
            owner = wrapper_owner
        elif wrapper_owner is not owner:
            return None, "BCUT wrappers do not share one VectorDescriptorWrapper owner"
        try:
            wrapper_hash = _source_sha256(wrapper)
        except (OSError, TypeError) as exc:
            return None, f"Wrapper source is unverified for {descriptor_id}: {type(exc).__name__}"
        if wrapper_hash != _BCUT_WRAPPER_SOURCE_SHA256:
            return None, f"Wrapper source SHA-256 differs for {descriptor_id}"

    if tuple(getattr(owner, "names", ())) != _BCUT_DESCRIPTOR_IDS:
        return None, "VectorDescriptorWrapper names order differs"
    if getattr(owner, "func_key", None) != "__BCUT2D":
        return None, "VectorDescriptorWrapper func_key differs"
    if getattr(owner, "func", None) is not rdMolDescriptors.BCUT2D:
        return None, "VectorDescriptorWrapper vector function binding differs"

    call_desc = getattr(owner, "call_desc", None)
    if (
        not inspect.ismethod(call_desc)
        or call_desc.__self__ is not owner
        or str(inspect.signature(call_desc)) != "(mol, index)"
    ):
        return None, "VectorDescriptorWrapper call_desc binding/signature differs"
    try:
        call_desc_hash = _source_sha256(call_desc.__func__)
    except (OSError, TypeError) as exc:
        return None, f"call_desc source is unverified: {type(exc).__name__}"
    if call_desc_hash != _BCUT_CALL_DESC_SOURCE_SHA256:
        return None, "call_desc source SHA-256 differs"
    if call_desc.__func__.__globals__.get("math") is not math:
        return None, "call_desc math binding differs"

    vector_doc = rdMolDescriptors.BCUT2D.__doc__ or ""
    if not _has_accredited_bcut_vector_overload(vector_doc):
        return None, "Documented default BCUT2D vector overload is unverified"
    charge_doc = rdPartialCharges.ComputeGasteigerCharges.__doc__ or ""
    if "nIter=12" not in charge_doc or "throwOnParamFailure=False" not in charge_doc:
        return None, "Documented Gasteiger contrast parameters are unverified"
    return registry, None


def _verify_bcut_member(item, registry: dict[str, object]) -> str | None:
    definition = item.definition
    descriptor_id = definition.identifier
    expected_reference = (
        "rdkit.Chem.Descriptors.descList:"
        f"{descriptor_id} -> rdkit.Chem.ChemUtils.DescriptorUtilities:"
        f"{descriptor_id}"
    )
    checks = (
        (definition.output_name == descriptor_id, "output identity"),
        (definition.provider == "rdkit", "provider"),
        (definition.provider_version == _ACCREDITED_RDKIT_VERSION, "provider version"),
        (definition.definition_version == "1", "definition version"),
        (definition.implementation_reference == expected_reference, "implementation reference"),
        (definition.parameter_names == (), "registered parameters"),
        (item.parameters == (), "parameter overrides"),
        (definition.calculator is registry.get(descriptor_id), "resolved callable identity"),
        (definition.calculator is getattr(Descriptors, descriptor_id, None), "wrapper identity"),
    )
    for matches, label in checks:
        if not matches:
            return f"Unverified {label} for {descriptor_id}"
    return None


def _missing_gasteiger_element(error_type: str | None, message: str | None) -> str | None:
    if error_type != "ValueError" or message is None:
        return None
    match = _MISSING_GASTEIGER_PATTERN.search(message)
    return match.group(1) if match is not None else None


def _probe_bcut_vector(
    molecule: Chem.Mol,
    *,
    probe_id: str,
    molecule_position: int,
    molecule_id: str,
    selected_member_references: tuple[str, ...],
) -> SharedBCUTProbe:
    try:
        raw_vector = rdMolDescriptors.BCUT2D(Chem.Mol(molecule))
    except Exception as exc:  # noqa: BLE001
        vector_type = type(exc).__name__
        vector_message = str(exc)
        element = _missing_gasteiger_element(vector_type, vector_message)
        contrast_attempted = element is not None
        contrast_type = None
        contrast_message = None
        contrast_element = None
        error = None
        if contrast_attempted:
            try:
                rdPartialCharges.ComputeGasteigerCharges(
                    Chem.Mol(molecule), 12, True
                )
            except Exception as contrast_exc:  # noqa: BLE001
                contrast_type = type(contrast_exc).__name__
                contrast_message = str(contrast_exc)
                contrast_element = _missing_gasteiger_element(
                    contrast_type, contrast_message
                )
            else:
                error = "Strict Gasteiger contrast completed without the vector exception"
        return SharedBCUTProbe(
            probe_id=probe_id,
            molecule_position=molecule_position,
            molecule_id=molecule_id,
            policy=_BCUT_PROBE_POLICY,
            selected_member_references=selected_member_references,
            vector_error_type=vector_type,
            vector_error_message=vector_message,
            explicit_element=element,
            contrast_attempted=contrast_attempted,
            contrast_error_type=contrast_type,
            contrast_error_message=contrast_message,
            contrast_element=contrast_element,
            error=error,
        )

    try:
        values = tuple(raw_vector)
    except TypeError as exc:
        return SharedBCUTProbe(
            probe_id,
            molecule_position,
            molecule_id,
            _BCUT_PROBE_POLICY,
            selected_member_references,
            error=f"Malformed BCUT2D vector ({type(exc).__name__}: {exc})",
        )
    if len(values) != len(_BCUT_DESCRIPTOR_IDS):
        return SharedBCUTProbe(
            probe_id,
            molecule_position,
            molecule_id,
            _BCUT_PROBE_POLICY,
            selected_member_references,
            error=f"Malformed BCUT2D vector length {len(values)}; expected 8",
        )

    components = []
    for index, (descriptor_id, value) in enumerate(
        zip(_BCUT_DESCRIPTOR_IDS, values)
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return SharedBCUTProbe(
                probe_id,
                molecule_position,
                molecule_id,
                _BCUT_PROBE_POLICY,
                selected_member_references,
                error=f"Malformed BCUT2D component {index}: non-numeric value",
            )
        kind, finite = _classify_number(value)
        components.append(BCUTVectorComponent(index, descriptor_id, kind, finite))
    return SharedBCUTProbe(
        probe_id,
        molecule_position,
        molecule_id,
        _BCUT_PROBE_POLICY,
        selected_member_references,
        tuple(components),
    )


def _bcut_not_evaluated(reason: str) -> RuleEvaluation:
    return RuleEvaluation(
        _BCUT_RULE_ID,
        _BCUT_RULE_REVISION,
        EvidenceStatus.NOT_EVALUATED,
        reason,
        limitations=("No auxiliary BCUT vector probe was run.",),
    )


def _bcut_unresolved(reason: str, probe_id: str | None = None) -> RuleEvaluation:
    return RuleEvaluation(
        _BCUT_RULE_ID,
        _BCUT_RULE_REVISION,
        EvidenceStatus.UNRESOLVED,
        reason,
        limitations=(
            "The diagnostic attempt does not attribute this result to Gasteiger parameters.",
            "No value was imputed or substituted.",
        ),
        shared_probe_id=probe_id,
    )


def _evaluate_bcut_cell(probe: SharedBCUTProbe) -> RuleEvaluation:
    vector_element = _missing_gasteiger_element(
        probe.vector_error_type, probe.vector_error_message
    )
    contrast_element = _missing_gasteiger_element(
        probe.contrast_error_type, probe.contrast_error_message
    )
    confirmed = (
        vector_element is not None
        and probe.contrast_attempted
        and contrast_element == vector_element
        and probe.contrast_error_type == probe.vector_error_type
        and probe.contrast_error_message == probe.vector_error_message
    )
    if confirmed:
        return RuleEvaluation(
            _BCUT_RULE_ID,
            _BCUT_RULE_REVISION,
            EvidenceStatus.CONFIRMED,
            "The accredited exception-to-NaN wrapper route and matching strict "
            "Gasteiger missing-parameter exception were reproduced.",
            category="suppressed_bcut_vector_missing_gasteiger_exception",
            symptom="The original scalar cell is non-finite while the vector exception is suppressed.",
            causal_observations=(
                f"Vector and strict contrast raised matching ValueError evidence for element {vector_element}.",
            ),
            limitations=(
                "Evidence is limited to this literal input and configuration.",
                "No historical scalar non-finite subtype or broader salt/metal behavior is inferred.",
                "Source and binding checks do not establish binary identity.",
            ),
            shared_probe_id=probe.probe_id,
        )
    if probe.vector_error_type is not None:
        reason = "BCUT vector exception and strict missing-parameter contrast were not concordant."
    elif probe.error is not None:
        reason = probe.error
    else:
        reason = "BCUT vector returned instead of reproducing the accredited exception-to-NaN route."
    return _bcut_unresolved(reason, probe.probe_id)


def _collect_bcut_diagnostics(
    batch: BatchResult,
    inputs: tuple[MoleculeInput, ...],
    execution_context_sha256: str,
    engine_batch_sha256: str,
) -> tuple[tuple[CellEvidence, ...], tuple[SharedBCUTProbe, ...]]:
    """Collect D06-BCUT-01 evidence from one existing diagnostic batch."""

    registry, provider_failure = _verify_bcut_provider()
    member_failures: dict[int, str | None] = {}
    for descriptor_position, item in enumerate(batch.resolved_profile.descriptors):
        if item.definition.identifier not in _BCUT_DESCRIPTOR_IDS:
            continue
        if provider_failure is not None:
            member_failures[descriptor_position] = provider_failure
        else:
            assert registry is not None
            member_failures[descriptor_position] = _verify_bcut_member(item, registry)

    probes = []
    evidence = []
    for molecule_position, (molecule_input, molecule_result) in enumerate(
        zip(inputs, batch.molecules)
    ):
        triggered_positions = tuple(
            position
            for position, cell in enumerate(molecule_result.descriptors)
            if cell.descriptor_id in _BCUT_DESCRIPTOR_IDS
            and member_failures.get(position) is None
            and cell.invocation_attempted
            and cell.status is DescriptorResultStatus.NON_FINITE
        )
        mismatch = None
        probe = None
        if triggered_positions:
            parsed = _parse_molecule(molecule_input.smiles)
            mismatch = _metadata_mismatch(parsed, molecule_result)
            if mismatch is None:
                selected_references = tuple(
                    f"{molecule_result.descriptors[position].descriptor_id}"
                    f"[index={_BCUT_DESCRIPTOR_IDS.index(molecule_result.descriptors[position].descriptor_id)}]"
                    for position in triggered_positions
                )
                probe = _probe_bcut_vector(
                    parsed.molecule,
                    probe_id=f"{_BCUT_RULE_ID}:probe:{molecule_position}",
                    molecule_position=molecule_position,
                    molecule_id=molecule_input.identifier,
                    selected_member_references=selected_references,
                )
                probes.append(probe)

        for descriptor_position, cell in enumerate(molecule_result.descriptors):
            evaluations: tuple[RuleEvaluation, ...] = ()
            if cell.descriptor_id in _BCUT_DESCRIPTOR_IDS:
                failure = member_failures.get(descriptor_position)
                if failure is not None:
                    evaluations = (_bcut_not_evaluated(failure),)
                elif not cell.invocation_attempted:
                    evaluations = (
                        _bcut_not_evaluated("The original engine cell was not invoked."),
                    )
                elif cell.status is DescriptorResultStatus.CALCULATED:
                    evaluations = (
                        RuleEvaluation(
                            _BCUT_RULE_ID,
                            _BCUT_RULE_REVISION,
                            EvidenceStatus.NOT_TRIGGERED,
                            "The accredited invoked scalar cell is finite; no auxiliary BCUT probe was run.",
                            category="finite_scalar",
                            limitations=("Not triggered is not scientific approval.",),
                        ),
                    )
                elif cell.status is not DescriptorResultStatus.NON_FINITE:
                    evaluations = (
                        _bcut_not_evaluated(
                            f"Original engine status {cell.status.value!r} is not eligible for this rule."
                        ),
                    )
                elif mismatch is not None:
                    evaluations = (_bcut_unresolved(mismatch),)
                else:
                    assert probe is not None
                    evaluations = (_evaluate_bcut_cell(probe),)
            evidence.append(
                CellEvidence(
                    molecule_id=molecule_result.identifier,
                    molecule_position=molecule_position,
                    descriptor_position=descriptor_position,
                    descriptor_result=cell,
                    execution_context_sha256=execution_context_sha256,
                    engine_batch_sha256=engine_batch_sha256,
                    rule_evaluations=evaluations,
                )
            )
    return tuple(evidence), tuple(probes)


def diagnose_bcut_descriptors(
    engine: DescriptorEngine,
    molecules: Iterable[MoleculeInput],
    profile,
) -> tuple[BatchResult, tuple[CellEvidence, ...], tuple[SharedBCUTProbe, ...]]:
    """Run one diagnostic batch and collect D06-BCUT-01 evidence internally."""

    inputs = tuple(molecules)
    batch = engine.calculate_batch(inputs, profile, mode=ExecutionMode.DIAGNOSTIC)
    execution_context_sha256 = batch.context.canonical_sha256
    engine_batch_sha256 = batch.canonical_sha256
    evidence, probes = _collect_bcut_diagnostics(
        batch,
        inputs,
        execution_context_sha256,
        engine_batch_sha256,
    )
    return batch, evidence, probes


def _merge_diagnostic_evidence(
    charge_evidence: tuple[CellEvidence, ...],
    bcut_evidence: tuple[CellEvidence, ...],
) -> tuple[CellEvidence, ...]:
    """Merge ordered rule evidence for identical cells from one engine batch."""

    if len(charge_evidence) != len(bcut_evidence):
        raise RuntimeError("Diagnostic collectors returned different cell counts.")

    merged = []
    for charge_cell, bcut_cell in zip(charge_evidence, bcut_evidence):
        charge_identity = (
            charge_cell.molecule_id,
            charge_cell.molecule_position,
            charge_cell.descriptor_position,
        )
        bcut_identity = (
            bcut_cell.molecule_id,
            bcut_cell.molecule_position,
            bcut_cell.descriptor_position,
        )
        if (
            charge_identity != bcut_identity
            or charge_cell.descriptor_result is not bcut_cell.descriptor_result
            or charge_cell.execution_context_sha256
            != bcut_cell.execution_context_sha256
            or charge_cell.engine_batch_sha256 != bcut_cell.engine_batch_sha256
        ):
            raise RuntimeError("Diagnostic collectors returned incompatible cell evidence.")
        merged.append(
            CellEvidence(
                molecule_id=charge_cell.molecule_id,
                molecule_position=charge_cell.molecule_position,
                descriptor_position=charge_cell.descriptor_position,
                descriptor_result=charge_cell.descriptor_result,
                execution_context_sha256=charge_cell.execution_context_sha256,
                engine_batch_sha256=charge_cell.engine_batch_sha256,
                rule_evaluations=(
                    charge_cell.rule_evaluations + bcut_cell.rule_evaluations
                ),
            )
        )
    return tuple(merged)


def _analyze_descriptor_diagnostics(
    engine: DescriptorEngine,
    molecules: Iterable[MoleculeInput],
    profile,
) -> tuple[
    BatchResult,
    tuple[CellEvidence, ...],
    tuple[SharedChargeProbe, ...],
    tuple[SharedBCUTProbe, ...],
]:
    """Collect both accredited diagnostic families from one engine batch."""

    inputs = tuple(molecules)
    batch = engine.calculate_batch(inputs, profile, mode=ExecutionMode.DIAGNOSTIC)
    execution_context_sha256 = batch.context.canonical_sha256
    engine_batch_sha256 = batch.canonical_sha256
    charge_evidence, charge_probes = _collect_partial_charge_diagnostics(
        batch,
        inputs,
        execution_context_sha256,
        engine_batch_sha256,
    )
    bcut_evidence, bcut_probes = _collect_bcut_diagnostics(
        batch,
        inputs,
        execution_context_sha256,
        engine_batch_sha256,
    )
    return (
        batch,
        _merge_diagnostic_evidence(charge_evidence, bcut_evidence),
        charge_probes,
        bcut_probes,
    )


_REPORT_SCHEMA_VERSION = "1.0"
_REPORT_ARTIFACT_ID = "descriptor_diagnostic_report"
_REPORT_RULESET_VERSION = "1.0"
_REGISTERED_RULES = (PARTIAL_CHARGE_RULE, BCUT_RULE)
_FINDING_STATUSES = {
    EvidenceStatus.SUSPECTED,
    EvidenceStatus.CONFIRMED,
    EvidenceStatus.UNRESOLVED,
}
_REPORT_LIMITATIONS = (
    (
        "Coverage is restricted to the registered D06-CHG-01 and D06-BCUT-01 rules; "
        "uncovered descriptors receive no inferred diagnostic conclusion."
    ),
    "Calculated cells and not_triggered rule evaluations do not establish scientific approval.",
    "Expected source SHA-256 values are provenance references and do not prove binary identity.",
    (
        "Diagnostic evidence is limited to the literal inputs, resolved profile, catalog, provider "
        "versions, and execution configuration recorded in this report."
    ),
    (
        "Empty input or zero findings does not establish the absence of anomalies outside recorded "
        "rule coverage."
    ),
)


def _canonical_document_json(document: dict[str, object]) -> str:
    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _canonical_document_sha256(document: dict[str, object]) -> str:
    return hashlib.sha256(_canonical_document_json(document).encode("utf-8")).hexdigest()


def _registered_rule_document(rule: DiagnosticRule) -> dict[str, object]:
    document = rule.to_dict()
    if rule is PARTIAL_CHARGE_RULE:
        source_references = tuple(_CHARGE_SOURCE_SHA256.items())
    else:
        source_references = (
            ("BCUT2D scalar wrapper", _BCUT_WRAPPER_SOURCE_SHA256),
            ("VectorDescriptorWrapper.call_desc", _BCUT_CALL_DESC_SOURCE_SHA256),
        )
    document["expected_source_hash_references"] = [
        {
            "label": label,
            "sha256": digest,
            "reference_kind": "expected_inspect_getsource_utf8_sha256",
            "binary_identity_proof": False,
        }
        for label, digest in source_references
    ]
    return document


def _report_coverage(
    batch: BatchResult,
    evidence: tuple[CellEvidence, ...],
) -> dict[str, object]:
    status_counts = {
        status.value: batch.status_counts.get(status.value, 0)
        for status in DescriptorResultStatus
    }
    rule_status_counts = {
        rule.rule_id: {status.value: 0 for status in EvidenceStatus}
        for rule in _REGISTERED_RULES
    }
    for cell in evidence:
        for evaluation in cell.rule_evaluations:
            rule_status_counts[evaluation.rule_id][evaluation.evidence_status.value] += 1

    invoked_cell_count = sum(
        cell.descriptor_result.invocation_attempted for cell in evidence
    )
    cells_with_records = sum(bool(cell.rule_evaluations) for cell in evidence)
    evaluated_cells = sum(
        any(
            evaluation.evidence_status is not EvidenceStatus.NOT_EVALUATED
            for evaluation in cell.rule_evaluations
        )
        for cell in evidence
    )
    only_not_evaluated_cells = sum(
        bool(cell.rule_evaluations)
        and all(
            evaluation.evidence_status is EvidenceStatus.NOT_EVALUATED
            for evaluation in cell.rule_evaluations
        )
        for cell in evidence
    )
    return {
        "catalog_definition_count": batch.catalog_definition_count,
        "selected_descriptor_ids": list(batch.descriptor_ids),
        "selected_descriptor_count": len(batch.descriptor_ids),
        "molecule_count": len(batch.molecules),
        "cell_count": batch.cell_count,
        "cell_status_counts": status_counts,
        "invoked_cell_count": invoked_cell_count,
        "noninvoked_cell_count": batch.cell_count - invoked_cell_count,
        "cells_with_registered_rule_evaluations": cells_with_records,
        "cells_without_registered_rule_evaluations": batch.cell_count
        - cells_with_records,
        "evaluated_cell_count": evaluated_cells,
        "cells_with_only_not_evaluated_records": only_not_evaluated_cells,
        "recorded_rule_evaluation_count": sum(
            len(cell.rule_evaluations) for cell in evidence
        ),
        "registered_rule_count": len(_REGISTERED_RULES),
        "rule_evidence_status_counts": rule_status_counts,
    }


def _report_findings(evidence: tuple[CellEvidence, ...]) -> dict[str, object]:
    findings = []
    for cell_index, cell in enumerate(evidence):
        for evaluation_index, evaluation in enumerate(cell.rule_evaluations):
            if evaluation.evidence_status not in _FINDING_STATUSES:
                continue
            findings.append(
                {
                    "cell_evidence_index": cell_index,
                    "rule_evaluation_index": evaluation_index,
                    "molecule_position": cell.molecule_position,
                    "molecule_id": cell.molecule_id,
                    "descriptor_position": cell.descriptor_position,
                    "descriptor_id": cell.descriptor_result.descriptor_id,
                    "rule_id": evaluation.rule_id,
                    "rule_revision": evaluation.rule_revision,
                    "evidence_status": evaluation.evidence_status.value,
                }
            )

    affected_cells = {
        (finding["molecule_position"], finding["descriptor_position"])
        for finding in findings
    }
    affected_rule_ids = tuple(dict.fromkeys(finding["rule_id"] for finding in findings))
    affected_descriptor_ids = tuple(
        dict.fromkeys(finding["descriptor_id"] for finding in findings)
    )
    return {
        "rule_count": len(affected_rule_ids),
        "finding_count": len(findings),
        "distinct_affected_cell_count": len(affected_cells),
        "distinct_affected_descriptor_count": len(affected_descriptor_ids),
        "affected_rule_ids": list(affected_rule_ids),
        "affected_descriptor_ids": list(affected_descriptor_ids),
        "items": findings,
    }


@dataclass(frozen=True)
class DescriptorDiagnosticReport:
    """Immutable single-batch diagnostic result with strict JSON serialization."""

    batch: BatchResult
    cell_evidence: tuple[CellEvidence, ...]
    charge_probes: tuple[SharedChargeProbe, ...]
    bcut_probes: tuple[SharedBCUTProbe, ...]

    def _content_document(self) -> dict[str, object]:
        engine_result = self.batch.to_dict()
        engine_result_sha256 = _canonical_document_sha256(engine_result)
        profile_document = engine_result["profile"]
        context = self.batch.context
        return {
            "schema_version": _REPORT_SCHEMA_VERSION,
            "artifact_id": _REPORT_ARTIFACT_ID,
            "ruleset_version": _REPORT_RULESET_VERSION,
            "scope": {
                "description": (
                    "One diagnostic-mode descriptor batch with evidence from explicitly "
                    "registered rules only."
                ),
                "registered_rule_ids": [rule.rule_id for rule in _REGISTERED_RULES],
                "calculation_reused": True,
                "implicit_profile_selection": False,
            },
            "limitations": list(_REPORT_LIMITATIONS),
            "registered_rules": [
                _registered_rule_document(rule) for rule in _REGISTERED_RULES
            ],
            "environment": {
                "python": context.python_version,
                "rdkit": context.rdkit_version,
                "hddflyzer": context.hddflyzer_version,
                "provider_versions": {
                    provider: list(versions)
                    for provider, versions in context.provider_versions
                },
                "platform": {
                    "system": platform.system(),
                    "architecture": platform.machine(),
                },
            },
            "provenance": {
                "execution_context_sha256": context.canonical_sha256,
                "catalog": {
                    "definition_count": context.catalog_definition_count,
                    "canonical_sha256": context.catalog_canonical_sha256,
                },
                "profile": json.loads(
                    json.dumps(
                        profile_document,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                ),
            },
            "engine_result_canonical_sha256": engine_result_sha256,
            "engine_result": engine_result,
            "cell_evidence": [cell.to_dict() for cell in self.cell_evidence],
            "charge_probes": [probe.to_dict() for probe in self.charge_probes],
            "bcut_probes": [probe.to_dict() for probe in self.bcut_probes],
            "coverage": _report_coverage(self.batch, self.cell_evidence),
            "findings": _report_findings(self.cell_evidence),
        }

    @property
    def canonical_content_sha256(self) -> str:
        """Hash the strict canonical content, excluding only this hash field."""

        return _canonical_document_sha256(self._content_document())

    def to_dict(self) -> dict[str, object]:
        """Return a fresh strict-JSON-compatible diagnostic document."""

        document = self._content_document()
        document["canonical_content_sha256"] = _canonical_document_sha256(document)
        return document

    def canonical_json(self) -> str:
        """Serialize deterministically while rejecting nonstandard JSON numbers."""

        return _canonical_document_json(self.to_dict())


def analyze_descriptor_diagnostics(
    engine: DescriptorEngine,
    molecules: Iterable[MoleculeInput],
    profile,
) -> DescriptorDiagnosticReport:
    """Run both registered diagnostic families through one engine batch."""

    batch, evidence, charge_probes, bcut_probes = _analyze_descriptor_diagnostics(
        engine,
        molecules,
        profile,
    )
    return DescriptorDiagnosticReport(
        batch=batch,
        cell_evidence=evidence,
        charge_probes=charge_probes,
        bcut_probes=bcut_probes,
    )
