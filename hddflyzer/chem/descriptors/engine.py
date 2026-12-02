# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unified in-memory molecular descriptor calculation engine.

The engine consumes catalog definitions through resolved profiles.  It does
not contain descriptor-name dispatch, alter the legacy CSV workflow, or infer
scientific approval from a successful diagnostic calculation.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

import numpy as np
from rdkit import Chem, rdBase

from hddflyzer.version import __version__ as hddflyzer_version

from .catalog import DescriptorCatalog
from .full_catalog import catalog_canonical_fingerprint
from .model import (
    AvailabilityStatus,
    DescriptorDefinition,
    Dimensionality,
    SupportStatus,
)
from .profiles import (
    ProfileDefinition,
    ProfileProvenance,
    ResolvedDescriptor,
    ResolvedProfile,
    materialize_parameters,
    resolve_profile,
)
from .providers import (
    ProviderParameterEvidence,
    inspect_provider_parameter_evidence,
)

ENGINE_SCHEMA_VERSION = "1.2"
PARSING_POLICY = (
    "HDDFlyzer input grammar: one SMILES token, optionally followed by U+0020 "
    "spaces and exactly one |CXSMILES| extension; exactly zero or two literal "
    "vertical-bar delimiters are required, surrounding U+0020 spaces are "
    "accepted and preserved in raw_smiles, trailing payloads, repeated "
    "extensions, token whitespace, and control characters are rejected; "
    "CXSMILES is enabled and RDKit sanitization uses parseName=False, "
    "embedded conformers are removed, and canonical isomeric SMILES is recorded; "
    "no desalt, neutralization, tautomerization, stereochemistry removal, "
    "conformer generation, or other standardization is applied"
)
_BASE_CAPABILITIES = frozenset({"molecule", "molecule_2d"})
_DIAGNOSTIC_PENDING_REQUIREMENT = "coordinate_requirements_unreviewed"


def _parameter_evidence_document(
    evidence: ProviderParameterEvidence,
    registered_parameter_names: tuple[str, ...],
    parameter_overrides: tuple[tuple[str, object], ...],
) -> dict[str, object]:
    document = evidence.to_execution_dict(registered_parameter_names)
    supplied = {name for name, _ in parameter_overrides}
    missing_required = sorted(set(evidence.required_extra_parameters) - supplied)
    document["unresolved_required_overrides"] = missing_required
    if missing_required:
        document["contract_status"] = "unresolved_required_overrides"
    return document


class ExecutionMode(str, Enum):
    """Profile execution policy."""

    STRICT = "strict"
    DIAGNOSTIC = "diagnostic"


class DescriptorResultStatus(str, Enum):
    """Mutually exclusive state of one molecule/descriptor cell."""

    CALCULATED = "calculated"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"
    CALCULATION_ERROR = "calculation_error"
    NON_FINITE = "non_finite"
    INVALID_MOLECULE = "invalid_molecule"


class DescriptorReason(str, Enum):
    """Stable machine-readable reason for a cell state."""

    CALCULATED = "calculated"
    INVALID_SMILES_TYPE = "invalid_smiles_type"
    BLANK_SMILES = "blank_smiles"
    PARSE_FAILED = "parse_failed"
    SANITIZATION_FAILED = "sanitization_failed"
    ZERO_ATOM_MOLECULE = "zero_atom_molecule"
    MALFORMED_SMILES_FIELD = "malformed_smiles_field"
    CONFORMER_REQUIRED = "conformer_required"
    DIMENSIONALITY_NOT_AUTHORIZED = "dimensionality_not_authorized"
    AVAILABILITY_UNAVAILABLE = "availability_unavailable"
    AVAILABILITY_DEFERRED = "availability_deferred"
    IMPLEMENTATION_MISSING = "implementation_missing"
    SUPPORT_UNSUPPORTED = "support_unsupported"
    SUPPORT_DEFERRED = "support_deferred"
    CANDIDATE_POLICY_BLOCKED = "candidate_policy_blocked"
    REQUIREMENT_UNMET = "requirement_unmet"
    CALCULATOR_EXCEPTION = "calculator_exception"
    INVALID_RESULT_TYPE = "invalid_result_type"
    RESULT_NON_FINITE = "result_non_finite"


class DescriptorEngineError(ValueError):
    """Base class for engine-level input or configuration errors."""


class DuplicateMoleculeIdentifierError(DescriptorEngineError):
    """Raised before calculation when a batch repeats a molecule ID."""


class InvalidMoleculeIdentifierError(DescriptorEngineError):
    """Raised when a molecule ID is not an explicit non-empty string."""


@dataclass(frozen=True)
class MoleculeInput:
    """One explicit molecule identity and its unmodified input SMILES value."""

    identifier: str
    smiles: object

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise InvalidMoleculeIdentifierError(
                "Molecule identifier must be a non-empty string"
            )


@dataclass(frozen=True)
class ExecutionDescriptorContext:
    """Immutable descriptor configuration and observed provider signature."""

    descriptor_id: str
    output_name: str
    parameters: tuple[tuple[str, object], ...]
    provider_parameter_evidence: ProviderParameterEvidence
    registered_parameter_names: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "descriptor_id": self.descriptor_id,
            "output_name": self.output_name,
            "parameter_overrides": materialize_parameters(self.parameters),
            "provider_parameter_evidence": _parameter_evidence_document(
                self.provider_parameter_evidence,
                self.registered_parameter_names,
                self.parameters,
            ),
        }


@dataclass(frozen=True)
class ExecutionContext:
    """Requested policy and complete immutable provenance for one resolution."""

    execution_mode: ExecutionMode
    python_version: str
    rdkit_version: str
    hddflyzer_version: str
    provider_versions: tuple[tuple[str, tuple[str | None, ...]], ...]
    catalog_definition_count: int
    catalog_canonical_sha256: str
    profile_identifier: str
    profile_type: str
    profile_version: str
    profile_status: str
    profile_fingerprint: str
    profile_executable: bool
    profile_provenance: ProfileProvenance | None
    descriptors: tuple[ExecutionDescriptorContext, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": ENGINE_SCHEMA_VERSION,
            "execution_mode": self.execution_mode.value,
            "parsing_policy": PARSING_POLICY,
            "environment": {
                "python": self.python_version,
                "rdkit": self.rdkit_version,
                "hddflyzer": self.hddflyzer_version,
                "provider_versions": {
                    provider: list(versions)
                    for provider, versions in self.provider_versions
                },
            },
            "catalog": {
                "definition_count": self.catalog_definition_count,
                "canonical_sha256": self.catalog_canonical_sha256,
            },
            "profile": {
                "identifier": self.profile_identifier,
                "profile_type": self.profile_type,
                "version": self.profile_version,
                "status": self.profile_status,
                "fingerprint": self.profile_fingerprint,
                "executable": self.profile_executable,
                "provenance": (
                    self.profile_provenance.to_dict()
                    if self.profile_provenance is not None
                    else None
                ),
                "descriptors": [item.to_dict() for item in self.descriptors],
            },
        }

    @property
    def canonical_sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DescriptorResult:
    """Structured result for one resolved descriptor and one molecule."""

    descriptor_id: str
    output_name: str
    provider: str
    provider_version: str | None
    definition_version: str
    implementation_reference: str | None
    parameters: tuple[tuple[str, object], ...]
    provider_parameter_evidence: ProviderParameterEvidence
    registered_parameter_names: tuple[str, ...]
    availability: str
    support_status: str
    implementation_status: str
    scientific_status: str
    metadata_pending: tuple[str, ...]
    status: DescriptorResultStatus
    reason: DescriptorReason
    value: int | float | None = None
    invocation_attempted: bool = False
    invocation_mode: ExecutionMode | None = None
    diagnostic_execution: bool = False
    error_type: str | None = None
    error_message: str | None = None
    unmet_requirements: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return a strict-JSON-compatible representation."""

        return {
            "descriptor_id": self.descriptor_id,
            "output_name": self.output_name,
            "provider": self.provider,
            "provider_version": self.provider_version,
            "definition_version": self.definition_version,
            "implementation_reference": self.implementation_reference,
            "parameter_overrides": materialize_parameters(self.parameters),
            # Retained as a compatibility alias for the Increment 03 draft
            # schema; it always contains actual caller overrides only.
            "parameters": materialize_parameters(self.parameters),
            "provider_parameter_evidence": _parameter_evidence_document(
                self.provider_parameter_evidence,
                self.registered_parameter_names,
                self.parameters,
            ),
            "catalog_state": {
                "availability": self.availability,
                "support": self.support_status,
                "implementation": self.implementation_status,
                "scientific": self.scientific_status,
                "metadata_pending": list(self.metadata_pending),
            },
            "status": self.status.value,
            "reason": self.reason.value,
            "value": self.value,
            "invocation": {
                "attempted": self.invocation_attempted,
                "mode": (
                    self.invocation_mode.value
                    if self.invocation_mode is not None
                    else None
                ),
            },
            "diagnostic_execution": self.diagnostic_execution,
            "error": (
                {"type": self.error_type, "message": self.error_message}
                if self.error_type is not None
                else None
            ),
            "unmet_requirements": list(self.unmet_requirements),
        }


@dataclass(frozen=True)
class MoleculeResult:
    """Identity, parse outcome and fixed ordered descriptor schema for a molecule."""

    identifier: str
    raw_smiles: str | None
    raw_input_type: str
    canonical_isomeric_smiles: str | None
    valid: bool
    invalid_reason: DescriptorReason | None
    invalid_detail: str | None
    atom_count: int | None
    fragment_count: int | None
    formal_charge: int | None
    descriptors: tuple[DescriptorResult, ...]
    context: ExecutionContext

    @property
    def status_counts(self) -> dict[str, int]:
        counts = Counter(item.status.value for item in self.descriptors)
        return {
            status.value: counts.get(status.value, 0)
            for status in DescriptorResultStatus
        }

    @property
    def calculated_zero_count(self) -> int:
        return sum(
            item.status is DescriptorResultStatus.CALCULATED and item.value == 0
            for item in self.descriptors
        )

    def to_dict(self, *, include_context: bool = True) -> dict[str, object]:
        document: dict[str, object] = {
            "identifier": self.identifier,
            "raw_smiles": self.raw_smiles,
            "raw_input_type": self.raw_input_type,
            "canonical_isomeric_smiles": self.canonical_isomeric_smiles,
            "valid": self.valid,
            "invalid_reason": (
                self.invalid_reason.value if self.invalid_reason is not None else None
            ),
            "invalid_detail": self.invalid_detail,
            "atom_count": self.atom_count,
            "fragment_count": self.fragment_count,
            "formal_charge": self.formal_charge,
            "status_counts": self.status_counts,
            "calculated_zero_count": self.calculated_zero_count,
            "execution_context_sha256": self.context.canonical_sha256,
            "descriptors": [item.to_dict() for item in self.descriptors],
        }
        if include_context:
            document["execution_context"] = self.context.to_dict()
        return document


@dataclass(frozen=True)
class BatchResult:
    """Resolved execution context and ordered molecule results for one batch."""

    context: ExecutionContext
    resolved_profile: ResolvedProfile
    molecules: tuple[MoleculeResult, ...]

    @property
    def execution_mode(self) -> ExecutionMode:
        return self.context.execution_mode

    @property
    def catalog_definition_count(self) -> int:
        return self.context.catalog_definition_count

    @property
    def catalog_canonical_sha256(self) -> str:
        return self.context.catalog_canonical_sha256

    @property
    def descriptor_ids(self) -> tuple[str, ...]:
        return self.resolved_profile.descriptor_ids

    @property
    def status_counts(self) -> dict[str, int]:
        counts = Counter(
            descriptor.status.value
            for molecule in self.molecules
            for descriptor in molecule.descriptors
        )
        return {
            status.value: counts.get(status.value, 0)
            for status in DescriptorResultStatus
        }

    @property
    def cell_count(self) -> int:
        return sum(len(item.descriptors) for item in self.molecules)

    @property
    def calculated_zero_count(self) -> int:
        return sum(item.calculated_zero_count for item in self.molecules)

    def to_dict(self) -> dict[str, object]:
        context = self.context.to_dict()
        return {
            "schema_version": ENGINE_SCHEMA_VERSION,
            "execution_context": context,
            "execution_context_sha256": self.context.canonical_sha256,
            # Preserve convenient top-level access from the draft 1.0 schema.
            "execution_mode": context["execution_mode"],
            "parsing_policy": context["parsing_policy"],
            "environment": context["environment"],
            "catalog": context["catalog"],
            "profile": context["profile"],
            "summary": {
                "molecule_count": len(self.molecules),
                "descriptor_count": len(self.resolved_profile.descriptors),
                "cell_count": self.cell_count,
                "status_counts": self.status_counts,
                "calculated_zero_count": self.calculated_zero_count,
            },
            "molecules": [
                item.to_dict(include_context=False) for item in self.molecules
            ],
        }

    def canonical_json(self) -> str:
        """Serialize deterministically and reject every non-finite JSON value."""

        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @property
    def canonical_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _ParsedMolecule:
    molecule: Chem.Mol | None
    raw_smiles: str | None
    raw_input_type: str
    canonical_smiles: str | None
    invalid_reason: DescriptorReason | None
    invalid_detail: str | None


def _parse_molecule(value: object) -> _ParsedMolecule:
    raw_type = type(value).__name__
    if not isinstance(value, str):
        return _ParsedMolecule(
            None,
            None,
            raw_type,
            None,
            DescriptorReason.INVALID_SMILES_TYPE,
            f"SMILES must be a string, not {raw_type}",
        )
    if not value.strip(" "):
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.BLANK_SMILES,
            "SMILES is blank or whitespace only",
        )
    if any(unicodedata.category(character) == "Cc" for character in value):
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.MALFORMED_SMILES_FIELD,
            "SMILES field contains a control character or multiple lines",
        )

    smiles_field = value.strip(" ")
    delimiter_count = smiles_field.count("|")
    field_is_valid = delimiter_count in (0, 2)
    if delimiter_count == 0:
        field_is_valid = field_is_valid and not any(
            character.isspace() for character in smiles_field
        )
    elif delimiter_count == 2:
        opening = smiles_field.find("|")
        closing = smiles_field.rfind("|")
        prefix = smiles_field[:opening]
        token = prefix.rstrip(" ")
        separator = prefix[len(token) :]
        field_is_valid = (
            field_is_valid
            and closing == len(smiles_field) - 1
            and bool(token)
            and bool(separator)
            and all(character == " " for character in separator)
            and not any(character.isspace() for character in token)
        )
    if not field_is_valid:
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.MALFORMED_SMILES_FIELD,
            "SMILES field violates the HDDFlyzer SMILES/CXSMILES input grammar",
        )

    parser = Chem.SmilesParserParams()
    parser.sanitize = True
    parser.parseName = False
    parser.allowCXSMILES = True
    try:
        molecule = Chem.MolFromSmiles(smiles_field, parser)
    except Exception as exc:  # noqa: BLE001
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.SANITIZATION_FAILED,
            f"{type(exc).__name__}: {exc}",
        )
    if molecule is None:
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.PARSE_FAILED,
            "RDKit did not produce a molecule",
        )
    if molecule.GetNumAtoms() == 0:
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.ZERO_ATOM_MOLECULE,
            "RDKit molecule contains zero atoms",
        )
    # Scalar 1D/2D execution must not inherit embedded CXSMILES coordinates or
    # any other input conformer.  This is removal only; no coordinates are made.
    molecule.RemoveAllConformers()
    try:
        canonical = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
    except Exception as exc:  # noqa: BLE001
        return _ParsedMolecule(
            None,
            value,
            raw_type,
            None,
            DescriptorReason.SANITIZATION_FAILED,
            f"Canonicalization failed ({type(exc).__name__}: {exc})",
        )
    return _ParsedMolecule(molecule, value, raw_type, canonical, None, None)


def _build_execution_context(
    resolved: ResolvedProfile,
    catalog: DescriptorCatalog,
    mode: ExecutionMode,
) -> ExecutionContext:
    provider_versions: dict[str, set[str | None]] = {}
    descriptors = []
    for item in resolved.descriptors:
        definition = item.definition
        provider_versions.setdefault(definition.provider, set()).add(
            definition.provider_version
        )
        descriptors.append(
            ExecutionDescriptorContext(
                descriptor_id=definition.identifier,
                output_name=definition.output_name,
                parameters=item.parameters,
                provider_parameter_evidence=inspect_provider_parameter_evidence(
                    definition.calculator
                ),
                registered_parameter_names=definition.parameter_names,
            )
        )
    profile = resolved.definition
    return ExecutionContext(
        execution_mode=mode,
        python_version=platform.python_version(),
        rdkit_version=rdBase.rdkitVersion,
        hddflyzer_version=hddflyzer_version,
        provider_versions=tuple(
            (
                provider,
                tuple(
                    sorted(
                        versions,
                        key=lambda value: "" if value is None else value,
                    )
                ),
            )
            for provider, versions in sorted(provider_versions.items())
        ),
        catalog_definition_count=len(catalog),
        catalog_canonical_sha256=catalog_canonical_fingerprint(catalog),
        profile_identifier=profile.identifier,
        profile_type=profile.profile_type.value,
        profile_version=profile.version,
        profile_status=profile.status.value,
        profile_fingerprint=resolved.fingerprint,
        profile_executable=resolved.executable,
        profile_provenance=profile.provenance,
        descriptors=tuple(descriptors),
    )


def _base_result(
    item: ResolvedDescriptor,
    parameter_evidence: ProviderParameterEvidence,
    *,
    status: DescriptorResultStatus,
    reason: DescriptorReason,
    value: float | None = None,
    invocation_mode: ExecutionMode | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    unmet_requirements: tuple[str, ...] = (),
) -> DescriptorResult:
    definition = item.definition
    return DescriptorResult(
        descriptor_id=definition.identifier,
        output_name=definition.output_name,
        provider=definition.provider,
        provider_version=definition.provider_version,
        definition_version=definition.definition_version,
        implementation_reference=definition.implementation_reference,
        parameters=item.parameters,
        provider_parameter_evidence=parameter_evidence,
        registered_parameter_names=definition.parameter_names,
        availability=definition.availability.value,
        support_status=definition.support_status.value,
        implementation_status=definition.implementation_status.value,
        scientific_status=definition.scientific_status.value,
        metadata_pending=definition.metadata_pending,
        status=status,
        reason=reason,
        value=value,
        invocation_attempted=invocation_mode is not None,
        invocation_mode=invocation_mode,
        diagnostic_execution=invocation_mode is ExecutionMode.DIAGNOSTIC,
        error_type=error_type,
        error_message=error_message,
        unmet_requirements=unmet_requirements,
    )


def _diagnostic_eligibility(
    item: ResolvedDescriptor,
    parameter_evidence: ProviderParameterEvidence,
) -> DescriptorResult | None:
    definition = item.definition
    if (
        definition.dimensionality is Dimensionality.THREE_D
        or "conformer_3d" in definition.requirements
    ):
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.NOT_APPLICABLE,
            reason=DescriptorReason.CONFORMER_REQUIRED,
            unmet_requirements=("conformer_3d",),
        )
    if definition.availability is AvailabilityStatus.DEFERRED:
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.AVAILABILITY_DEFERRED,
        )
    if definition.availability is AvailabilityStatus.UNAVAILABLE:
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.AVAILABILITY_UNAVAILABLE,
        )
    if not callable(definition.calculator):
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.IMPLEMENTATION_MISSING,
        )
    if definition.support_status is SupportStatus.UNSUPPORTED:
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.SUPPORT_UNSUPPORTED,
        )
    if definition.support_status is SupportStatus.DEFERRED:
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.SUPPORT_DEFERRED,
        )
    if (
        definition.support_status is SupportStatus.CANDIDATE
        and definition.provider != "rdkit"
    ):
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.CANDIDATE_POLICY_BLOCKED,
        )

    if (
        definition.support_status is SupportStatus.SUPPORTED
        and definition.dimensionality is not Dimensionality.ONE_D_TWO_D
    ):
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.NOT_APPLICABLE,
            reason=DescriptorReason.DIMENSIONALITY_NOT_AUTHORIZED,
        )
    if definition.support_status is SupportStatus.CANDIDATE and not (
        definition.provider == "rdkit"
        and definition.dimensionality is Dimensionality.UNKNOWN
        and _DIAGNOSTIC_PENDING_REQUIREMENT in definition.requirements
    ):
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.UNAVAILABLE,
            reason=DescriptorReason.CANDIDATE_POLICY_BLOCKED,
        )

    ignored = (
        {_DIAGNOSTIC_PENDING_REQUIREMENT}
        if definition.provider == "rdkit"
        and definition.support_status is SupportStatus.CANDIDATE
        else set()
    )
    unmet = tuple(
        sorted(set(definition.requirements) - set(_BASE_CAPABILITIES) - ignored)
    )
    if unmet:
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.NOT_APPLICABLE,
            reason=DescriptorReason.REQUIREMENT_UNMET,
            unmet_requirements=unmet,
        )
    return None


def _numeric_result(
    item: ResolvedDescriptor,
    parameter_evidence: ProviderParameterEvidence,
    value: object,
    *,
    invocation_mode: ExecutionMode,
) -> DescriptorResult:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return _base_result(
            item,
            parameter_evidence,
            status=DescriptorResultStatus.CALCULATION_ERROR,
            reason=DescriptorReason.INVALID_RESULT_TYPE,
            invocation_mode=invocation_mode,
            error_type=type(value).__name__,
            error_message="Descriptor result is not a supported real numeric scalar",
        )
    if isinstance(value, (int, np.integer)):
        normalized: int | float = int(value)
    else:
        try:
            normalized = float(value)
        except (OverflowError, ValueError) as exc:
            return _base_result(
                item,
                parameter_evidence,
                status=DescriptorResultStatus.NON_FINITE,
                reason=DescriptorReason.RESULT_NON_FINITE,
                invocation_mode=invocation_mode,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
        if not math.isfinite(normalized):
            return _base_result(
                item,
                parameter_evidence,
                status=DescriptorResultStatus.NON_FINITE,
                reason=DescriptorReason.RESULT_NON_FINITE,
                invocation_mode=invocation_mode,
                error_type=type(value).__name__,
                error_message="Descriptor result is NaN or infinite",
            )
    return _base_result(
        item,
        parameter_evidence,
        status=DescriptorResultStatus.CALCULATED,
        reason=DescriptorReason.CALCULATED,
        value=normalized,
        invocation_mode=invocation_mode,
    )


class DescriptorEngine:
    """Reusable engine whose calculation loop dispatches registered callables."""

    def __init__(self, catalog: DescriptorCatalog):
        if not isinstance(catalog, DescriptorCatalog):
            raise TypeError("catalog must be a DescriptorCatalog")
        self._catalog = catalog

    @property
    def catalog(self) -> DescriptorCatalog:
        return self._catalog

    def _resolve(
        self,
        profile: str | ProfileDefinition,
        mode: ExecutionMode,
    ) -> ResolvedProfile:
        if isinstance(profile, ResolvedProfile):
            raise DescriptorEngineError(
                "Pass a ProfileDefinition or profile ID; pre-resolved profiles are "
                "not accepted because they bypass engine policy resolution"
            )
        resolved = resolve_profile(
            profile,
            self._catalog,
            require_executable=mode is ExecutionMode.STRICT,
            capabilities=_BASE_CAPABILITIES,
        )
        if not resolved.descriptors:
            raise DescriptorEngineError(
                f"Profile {resolved.definition.identifier!r} has no descriptors"
            )
        if mode is ExecutionMode.STRICT:
            forbidden = [
                item.definition.identifier
                for item in resolved.descriptors
                if item.definition.dimensionality is not Dimensionality.ONE_D_TWO_D
            ]
            if forbidden:
                raise DescriptorEngineError(
                    "Strict 1D/2D engine cannot execute descriptors outside "
                    "dimensionality=1d_2d: "
                    + ", ".join(forbidden)
                )
        return resolved

    def _calculate_valid_descriptor(
        self,
        molecule: Chem.Mol,
        item: ResolvedDescriptor,
        parameter_evidence: ProviderParameterEvidence,
        mode: ExecutionMode,
    ) -> DescriptorResult:
        if mode is ExecutionMode.DIAGNOSTIC:
            blocked = _diagnostic_eligibility(item, parameter_evidence)
            if blocked is not None:
                return blocked
        definition: DescriptorDefinition = item.definition
        parameters = materialize_parameters(item.parameters)
        calculator = definition.calculator
        try:
            if calculator is None:
                raise TypeError("'NoneType' object is not callable")
            value = calculator(Chem.Mol(molecule), **parameters)
        except Exception as exc:  # noqa: BLE001
            return _base_result(
                item,
                parameter_evidence,
                status=DescriptorResultStatus.CALCULATION_ERROR,
                reason=DescriptorReason.CALCULATOR_EXCEPTION,
                invocation_mode=mode,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
        return _numeric_result(
            item, parameter_evidence, value, invocation_mode=mode
        )

    def calculate_batch(
        self,
        molecules: Iterable[MoleculeInput],
        profile: str | ProfileDefinition,
        *,
        mode: ExecutionMode | str = ExecutionMode.STRICT,
    ) -> BatchResult:
        """Resolve once and calculate an ordered batch entirely in memory."""

        try:
            mode = ExecutionMode(mode)
        except ValueError as exc:
            raise DescriptorEngineError(f"Unknown execution mode {mode!r}") from exc
        inputs = tuple(molecules)
        if not all(isinstance(item, MoleculeInput) for item in inputs):
            raise TypeError("molecules must contain MoleculeInput instances")
        identifiers = [item.identifier for item in inputs]
        duplicates = sorted(
            identifier
            for identifier, count in Counter(identifiers).items()
            if count > 1
        )
        if duplicates:
            raise DuplicateMoleculeIdentifierError(
                "Duplicate molecule identifiers: " + ", ".join(duplicates)
            )

        resolved = self._resolve(profile, mode)
        context = _build_execution_context(resolved, self._catalog, mode)
        results = []
        for molecule_input in inputs:
            parsed = _parse_molecule(molecule_input.smiles)
            if parsed.molecule is None:
                invalid_reason = parsed.invalid_reason
                assert invalid_reason is not None
                descriptors = tuple(
                    _base_result(
                        item,
                        descriptor_context.provider_parameter_evidence,
                        status=DescriptorResultStatus.INVALID_MOLECULE,
                        reason=invalid_reason,
                    )
                    for item, descriptor_context in zip(
                        resolved.descriptors, context.descriptors
                    )
                )
                results.append(
                    MoleculeResult(
                        identifier=molecule_input.identifier,
                        raw_smiles=parsed.raw_smiles,
                        raw_input_type=parsed.raw_input_type,
                        canonical_isomeric_smiles=None,
                        valid=False,
                        invalid_reason=invalid_reason,
                        invalid_detail=parsed.invalid_detail,
                        atom_count=None,
                        fragment_count=None,
                        formal_charge=None,
                        descriptors=descriptors,
                        context=context,
                    )
                )
                continue

            molecule = parsed.molecule
            descriptors = tuple(
                self._calculate_valid_descriptor(
                    molecule,
                    item,
                    descriptor_context.provider_parameter_evidence,
                    mode,
                )
                for item, descriptor_context in zip(
                    resolved.descriptors, context.descriptors
                )
            )
            results.append(
                MoleculeResult(
                    identifier=molecule_input.identifier,
                    raw_smiles=parsed.raw_smiles,
                    raw_input_type=parsed.raw_input_type,
                    canonical_isomeric_smiles=parsed.canonical_smiles,
                    valid=True,
                    invalid_reason=None,
                    invalid_detail=None,
                    atom_count=molecule.GetNumAtoms(),
                    fragment_count=len(Chem.GetMolFrags(molecule)),
                    formal_charge=Chem.GetFormalCharge(molecule),
                    descriptors=descriptors,
                    context=context,
                )
            )

        return BatchResult(
            context=context,
            resolved_profile=resolved,
            molecules=tuple(results),
        )

    def calculate_molecule(
        self,
        identifier: str,
        smiles: object,
        profile: str | ProfileDefinition,
        *,
        mode: ExecutionMode | str = ExecutionMode.STRICT,
    ) -> MoleculeResult:
        """Calculate one molecule with the same batch engine and result semantics."""

        return self.calculate_batch(
            (MoleculeInput(identifier, smiles),), profile, mode=mode
        ).molecules[0]


def calculate_batch(
    molecules: Iterable[MoleculeInput],
    profile: str | ProfileDefinition,
    catalog: DescriptorCatalog,
    *,
    mode: ExecutionMode | str = ExecutionMode.STRICT,
) -> BatchResult:
    """Functional entry point for a reusable in-memory batch calculation."""

    return DescriptorEngine(catalog).calculate_batch(molecules, profile, mode=mode)


def calculate_molecule(
    identifier: str,
    smiles: object,
    profile: str | ProfileDefinition,
    catalog: DescriptorCatalog,
    *,
    mode: ExecutionMode | str = ExecutionMode.STRICT,
) -> MoleculeResult:
    """Functional entry point for a single in-memory molecule calculation."""

    return DescriptorEngine(catalog).calculate_molecule(
        identifier, smiles, profile, mode=mode
    )
