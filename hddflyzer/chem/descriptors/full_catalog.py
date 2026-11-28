# SPDX-License-Identifier: LGPL-3.0-or-later

"""Complete live-RDKit catalog registration and reproducible evidence.

This module extends the accepted 68-definition historical catalog without
changing its default behavior.  The public path is intentionally explicit::

    catalog = build_full_catalog()
    profile = build_complete_rdkit_profile()
    resolved = resolve_profile(profile, catalog)

The profile helper is exported from :mod:`hddflyzer.chem.descriptors`; it is a
non-executable proposal, not a calculation engine or a scientific approval.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import inspect
import json

from .catalog import DescriptorCatalog
from .legacy import build_legacy_definitions, validate_rdkit_inventory_runtime
from .model import (
    AvailabilityStatus,
    DescriptorDefinition,
    Dimensionality,
    ImplementationStatus,
    ScientificStatus,
    SupportStatus,
)
from .providers import (
    RdkitInventory,
    RdkitInventoryEntry,
    build_safe_rdkit_registry,
    discover_rdkit_inventory,
)


EXPANSION_SCHEMA_VERSION = "1.1"


class FullCatalogError(ValueError):
    """Base class for unsafe full-catalog reconciliation."""


class FullCatalogCollisionError(FullCatalogError):
    """Raised when a registry name cannot preserve existing identity semantics."""


@dataclass(frozen=True)
class RegistryCatalogMapping:
    """One live registry name mapped to one catalog definition."""

    registry_name: str
    catalog_id: str
    reused_legacy_definition: bool
    registry_implementation: str
    provider_version: str
    family_rationale: str
    rationale: str
    definition: DescriptorDefinition
    parameter_evidence: "_ParameterEvidence"

    def to_dict(self) -> dict:
        """Return deterministic evidence for this mapping."""

        definition = self.definition
        return {
            "registry_name": self.registry_name,
            "catalog_id": self.catalog_id,
            "output_name": definition.output_name,
            "reused_legacy_definition": self.reused_legacy_definition,
            "registry_implementation": self.registry_implementation,
            "implementation_reference": definition.implementation_reference,
            "provider_version": self.provider_version,
            "availability": definition.availability.value,
            "support_status": definition.support_status.value,
            "implementation_status": definition.implementation_status.value,
            "scientific_status": definition.scientific_status.value,
            "family": definition.family,
            "family_rationale": self.family_rationale,
            "dimensionality": definition.dimensionality.value,
            "requirements": list(definition.requirements),
            "parameter_names": list(definition.parameter_names),
            "provider_parameter_evidence": self.parameter_evidence.to_dict(),
            "metadata_pending": list(definition.metadata_pending),
            "source": definition.source,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class FullCatalogReconciliation:
    """Runtime-verified full catalog plus its ordered registry mapping."""

    inventory: RdkitInventory
    catalog: DescriptorCatalog
    mappings: tuple[RegistryCatalogMapping, ...]
    reused_legacy_count: int
    new_definition_count: int


@dataclass(frozen=True)
class _FamilyEvidence:
    family: str
    rationale: str


@dataclass(frozen=True)
class _ParameterEvidence:
    """Deterministic signature evidence without exposing provider kwargs."""

    molecule_argument: str | None
    known_defaults: tuple[tuple[str, object], ...]
    opaque_defaults: tuple[str, ...]
    required_extra_parameters: tuple[str, ...]
    variadic_parameters: tuple[str, ...]
    signature_available: bool

    def to_dict(self) -> dict:
        return {
            "catalog_contract": "no configurable parameters exposed",
            "signature_available": self.signature_available,
            "molecule_argument": self.molecule_argument,
            "known_defaults": dict(self.known_defaults),
            "opaque_defaults": list(self.opaque_defaults),
            "required_extra_parameters": list(self.required_extra_parameters),
            "variadic_parameters": list(self.variadic_parameters),
        }


# These assignments use provider source modules, not descriptor-name guesses.
# The labels remain broad; definition, units, domain and coordinate contracts
# are still pending for every newly registered descriptor.
_MODULE_FAMILIES: dict[str, _FamilyEvidence] = {
    "rdkit.Chem.ChemUtils.DescriptorUtilities": _FamilyEvidence(
        "bcut",
        "RDKit source locator is ChemUtils.DescriptorUtilities (BCUT implementation family).",
    ),
    "rdkit.Chem.Crippen": _FamilyEvidence(
        "physicochemical",
        "RDKit source locator is the Crippen descriptor module.",
    ),
    "rdkit.Chem.EState.EState": _FamilyEvidence(
        "electronic",
        "RDKit source locator is the electrotopological-state module.",
    ),
    "rdkit.Chem.EState.EState_VSA": _FamilyEvidence(
        "electronic_surface",
        "RDKit source locator is the EState/VSA descriptor module.",
    ),
    "rdkit.Chem.Fragments": _FamilyEvidence(
        "fragment_count",
        "RDKit source locator is the functional-group fragment-count module.",
    ),
    "rdkit.Chem.GraphDescriptors": _FamilyEvidence(
        "topological",
        "RDKit source locator is GraphDescriptors.",
    ),
    "rdkit.Chem.Lipinski": _FamilyEvidence(
        "structural_count",
        "RDKit source locator is the Lipinski descriptor/count module.",
    ),
    "rdkit.Chem.MolSurf": _FamilyEvidence(
        "molecular_surface",
        "RDKit source locator is MolSurf.",
    ),
    "rdkit.Chem.QED": _FamilyEvidence(
        "drug_likeness",
        "RDKit source locator is QED; ownership remains RDKit.",
    ),
    "rdkit.Chem.SpacialScore": _FamilyEvidence(
        "structural_complexity",
        "RDKit source locator is SpacialScore; broader scientific metadata remains pending.",
    ),
}


def _family_evidence(entry: RdkitInventoryEntry) -> _FamilyEvidence:
    module = entry.implementation.partition(":")[0]
    return _MODULE_FAMILIES.get(
        module,
        _FamilyEvidence(
            "unknown",
            f"Installed callable source {module!r} does not establish a scientific family by itself.",
        ),
    )


def _parameter_evidence(calculator: object | None) -> _ParameterEvidence:
    if not callable(calculator):
        return _ParameterEvidence(None, (), (), (), (), False)
    try:
        parameters = tuple(inspect.signature(calculator).parameters.values())
    except (TypeError, ValueError):
        return _ParameterEvidence(None, (), (), (), (), False)

    molecule_argument = None
    known_defaults = []
    opaque_defaults = []
    required_extra = []
    variadic = []
    for parameter in parameters:
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            variadic.append(parameter.name)
            continue
        if molecule_argument is None:
            molecule_argument = parameter.name
            continue
        if parameter.default is inspect.Parameter.empty:
            required_extra.append(parameter.name)
        elif parameter.default is None or isinstance(
            parameter.default, (str, bool, int, float)
        ):
            known_defaults.append((parameter.name, parameter.default))
        else:
            opaque_defaults.append(parameter.name)
    return _ParameterEvidence(
        molecule_argument=molecule_argument,
        known_defaults=tuple(known_defaults),
        opaque_defaults=tuple(opaque_defaults),
        required_extra_parameters=tuple(required_extra),
        variadic_parameters=tuple(variadic),
        signature_available=True,
    )


def _runtime_inventory(inventory: RdkitInventory | None) -> RdkitInventory:
    runtime = discover_rdkit_inventory()
    if inventory is not None:
        return validate_rdkit_inventory_runtime(inventory, runtime)
    return runtime


def _new_registry_definition(
    entry: RdkitInventoryEntry,
    inventory: RdkitInventory,
    calculator: object | None,
    problem: str | None,
) -> tuple[DescriptorDefinition, _FamilyEvidence]:
    family = _family_evidence(entry)
    metadata_pending = [
        "definition",
        "unit_or_convention",
        "domain",
        "coordinate_requirements",
        "parameter_contract",
    ]
    if family.family == "unknown":
        metadata_pending.append("family")

    callable_available = callable(calculator)
    if callable_available:
        availability = AvailabilityStatus.AVAILABLE
        support = SupportStatus.CANDIDATE
        implementation = ImplementationStatus.STRUCTURALLY_VERIFIED
        note = (
            "Live registry callable identity is verified. The future engine would use "
            "the provider's fixed default invocation; configurable parameters and "
            "coordinate requirements remain unreviewed."
        )
    else:
        availability = AvailabilityStatus.UNAVAILABLE
        support = SupportStatus.UNSUPPORTED
        implementation = ImplementationStatus.NOT_VALIDATED
        note = f"Live registry implementation is unavailable: {problem or 'unknown problem'}."

    definition = DescriptorDefinition(
        identifier=entry.name,
        output_name=entry.name,
        provider="rdkit",
        calculator=calculator if callable_available else None,
        family=family.family,
        definition=None,
        source=(
            f"rdkit.Chem.Descriptors.descList[{entry.name!r}] -> "
            f"{entry.implementation}"
        ),
        unit_or_convention=None,
        dimensionality=Dimensionality.UNKNOWN,
        provider_version=inventory.rdkit_version,
        requirements=("molecule", "coordinate_requirements_unreviewed"),
        parameter_names=(),
        support_status=support,
        availability=availability,
        implementation_status=implementation,
        scientific_status=ScientificStatus.NOT_REVIEWED,
        implementation_reference=(
            f"rdkit.Chem.Descriptors.descList:{entry.name} -> "
            f"{entry.implementation}"
        ),
        metadata_pending=tuple(metadata_pending),
        notes=note,
    )
    return definition, family


def build_full_catalog_reconciliation(
    inventory: RdkitInventory | None = None,
) -> FullCatalogReconciliation:
    """Build the full catalog from a runtime-compatible RDKit inventory.

    The 68 historical definitions are registered first and reused whenever a
    live name resolves to the same callable identity.  New definitions follow
    live ``descList`` order.  Duplicate names are rejected before any lookup is
    constructed.
    """

    inventory = _runtime_inventory(inventory)
    if inventory.duplicate_names:
        names = ", ".join(inventory.duplicate_names)
        raise FullCatalogCollisionError(
            f"RDKit registry contains duplicate names and cannot be bound safely: {names}"
        )

    registry, registry_problems = build_safe_rdkit_registry()
    catalog = DescriptorCatalog(build_legacy_definitions())
    mappings: list[RegistryCatalogMapping] = []
    reused_legacy_count = 0
    new_definition_count = 0
    mapped_ids: dict[str, str] = {}

    for entry in inventory.entries:
        calculator = registry.get(entry.name)
        problem = registry_problems.get(entry.name)
        if entry.available != callable(calculator):
            raise FullCatalogError(
                f"Inventory availability for {entry.name!r} changed while binding callables"
            )

        matches = catalog.matches(entry.name)
        if len(matches) > 1:
            ids = ", ".join(item.identifier for item in matches)
            raise FullCatalogCollisionError(
                f"RDKit name {entry.name!r} ambiguously matches legacy IDs: {ids}"
            )

        reused = False
        if matches:
            definition = matches[0]
            same_callable = callable(calculator) and definition.calculator is calculator
            same_unavailable_binding = (
                not callable(calculator)
                and definition.provider == "rdkit"
                and definition.source is not None
                and "rdkit.Chem.Descriptors.descList" in definition.source
            )
            if not (same_callable or same_unavailable_binding):
                raise FullCatalogCollisionError(
                    f"RDKit name {entry.name!r} collides with legacy ID "
                    f"{definition.identifier!r} without the same implementation identity"
                )
            reused = True
            reused_legacy_count += 1
            if same_callable:
                family_rationale = (
                    "Preserved the accepted Increment 01 legacy family and stable "
                    "identity; the live registry callable is the same object."
                )
                rationale = (
                    f"Reuses historical catalog ID {definition.identifier!r}; no "
                    "duplicate definition was registered for this RDKit name."
                )
            else:
                unavailable_reason = problem or "registry callable is unavailable"
                family_rationale = (
                    "Preserved the accepted Increment 01 legacy family and stable "
                    "identity. No positive callable-identity verification is claimed "
                    f"because the expected binding is unavailable: {unavailable_reason}."
                )
                rationale = (
                    f"Reuses unavailable historical catalog ID "
                    f"{definition.identifier!r} without registering a duplicate. "
                    f"Provider reason: {unavailable_reason}."
                )
        else:
            definition, family = _new_registry_definition(
                entry, inventory, calculator, problem
            )
            catalog.register(definition)
            new_definition_count += 1
            family_rationale = family.rationale
            rationale = (
                "New stable definition registered from the live RDKit registry. "
                "Callable presence is structural evidence only; numerical validation "
                "and scientific approval are not claimed."
            )

        previous_name = mapped_ids.get(definition.identifier)
        if previous_name is not None:
            raise FullCatalogCollisionError(
                f"RDKit names {previous_name!r} and {entry.name!r} map to the same "
                f"catalog ID {definition.identifier!r}"
            )
        mapped_ids[definition.identifier] = entry.name
        mappings.append(
            RegistryCatalogMapping(
                registry_name=entry.name,
                catalog_id=definition.identifier,
                reused_legacy_definition=reused,
                registry_implementation=entry.implementation,
                provider_version=inventory.rdkit_version,
                family_rationale=family_rationale,
                rationale=rationale,
                definition=definition,
                parameter_evidence=_parameter_evidence(calculator),
            )
        )

    if len(mappings) != inventory.unique_name_count:
        raise FullCatalogError(
            "Full-catalog mapping count does not match the unique live registry names"
        )

    return FullCatalogReconciliation(
        inventory=inventory,
        catalog=catalog,
        mappings=tuple(mappings),
        reused_legacy_count=reused_legacy_count,
        new_definition_count=new_definition_count,
    )


def build_full_catalog(inventory: RdkitInventory | None = None) -> DescriptorCatalog:
    """Return the historical catalog expanded to the complete live registry."""

    return build_full_catalog_reconciliation(inventory).catalog


def catalog_canonical_fingerprint(catalog: DescriptorCatalog) -> str:
    """Hash ordered catalog metadata, not callable bytecode or file bytes."""

    payload = [
        {
            **definition.identity_payload(),
            "metadata_pending": list(definition.metadata_pending),
            "notes": definition.notes,
        }
        for definition in catalog
    ]
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _status_counts(catalog: DescriptorCatalog) -> dict[str, dict[str, int]]:
    dimensions = {
        "availability": (definition.availability.value for definition in catalog),
        "support": (definition.support_status.value for definition in catalog),
        "implementation": (
            definition.implementation_status.value for definition in catalog
        ),
        "scientific": (definition.scientific_status.value for definition in catalog),
    }
    return {
        name: dict(sorted(Counter(values).items()))
        for name, values in dimensions.items()
    }


def full_catalog_expansion_document(
    inventory: RdkitInventory | None = None,
) -> dict:
    """Build the deterministic machine-readable Increment 02 evidence report."""

    reconciliation = build_full_catalog_reconciliation(inventory)
    catalog = reconciliation.catalog
    mappings = reconciliation.mappings

    # Local import avoids making profile definitions depend on evidence export.
    from .profiles import BUILTIN_PROFILES, build_complete_rdkit_profile

    complete_profile = build_complete_rdkit_profile(reconciliation.inventory)
    profile_configurations = [
        {
            "identifier": profile.identifier,
            "profile_type": profile.profile_type.value,
            "version": profile.version,
            "status": profile.status.value,
            "member_count": len(profile.members),
            "provenance": (
                profile.provenance.to_dict()
                if profile.provenance is not None
                else None
            ),
        }
        for profile in (*BUILTIN_PROFILES.values(), complete_profile)
    ]
    complete_names = {member.reference for member in complete_profile.members}
    excluded_names = [
        mapping.registry_name
        for mapping in mappings
        if mapping.registry_name not in complete_names
    ]
    registry_ids = {mapping.catalog_id for mapping in mappings}
    extra_historical_count = sum(
        definition.identifier not in registry_ids for definition in catalog
    )
    alias_map = {
        mapping.registry_name: mapping.catalog_id
        for mapping in mappings
        if mapping.registry_name != mapping.catalog_id
    }
    registered_callable_count = sum(
        callable(mapping.definition.calculator) for mapping in mappings
    )
    technically_supported_count = sum(
        mapping.definition.support_status is SupportStatus.SUPPORTED
        and mapping.definition.availability is AvailabilityStatus.AVAILABLE
        for mapping in mappings
    )
    numerically_validated_count = sum(
        mapping.definition.implementation_status is ImplementationStatus.VALIDATED
        for mapping in mappings
    )
    scientifically_approved_count = sum(
        mapping.definition.scientific_status is ScientificStatus.APPROVED
        for mapping in mappings
    )

    core = {
        "schema_version": EXPANSION_SCHEMA_VERSION,
        "artifact_id": "rdkit_full_catalog_expansion",
        "scope": "rdkit.Chem.Descriptors.descList only",
        "interpretation": (
            "Registration, callable availability, technical support, numerical "
            "validation and scientific approval are independent states."
        ),
        "hash_semantics": (
            "canonical_content_sha256 hashes this JSON object without that field, "
            "using sorted compact UTF-8 JSON; it is not a byte-level file hash or "
            "callable-bytecode attestation."
        ),
        "rdkit_version": reconciliation.inventory.rdkit_version,
        "rdkit_inventory_sha256": reconciliation.inventory.fingerprint,
        "counts": {
            "registry_entry_count": reconciliation.inventory.entry_count,
            "registry_unique_name_count": reconciliation.inventory.unique_name_count,
            "registry_mapping_count": len(mappings),
            "registry_callable_count": registered_callable_count,
            "reused_legacy_definition_count": reconciliation.reused_legacy_count,
            "new_rdkit_definition_count": reconciliation.new_definition_count,
            "registry_backed_definition_count": len(registry_ids),
            "extra_historical_definition_count": extra_historical_count,
            "catalog_definition_count": len(catalog),
            "pending_metadata_definition_count": sum(
                bool(definition.metadata_pending) for definition in catalog
            ),
            "unavailable_catalog_definition_count": sum(
                definition.availability is AvailabilityStatus.UNAVAILABLE
                for definition in catalog
            ),
            "technically_supported_registry_count": technically_supported_count,
            "numerically_validated_registry_count": numerically_validated_count,
            "scientifically_approved_registry_count": scientifically_approved_count,
            "complete_profile_member_count": len(complete_profile.members),
            "complete_profile_exclusion_count": len(excluded_names),
        },
        "duplicate_registry_names": list(reconciliation.inventory.duplicate_names),
        "historical_alias_map": alias_map,
        "status_counts": _status_counts(catalog),
        "catalog_canonical_sha256": catalog_canonical_fingerprint(catalog),
        "profile_configurations": profile_configurations,
        "complete_profile_registry_exclusions": excluded_names,
        "entries": [mapping.to_dict() for mapping in mappings],
    }
    encoded = json.dumps(
        core,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return {
        **core,
        "canonical_content_sha256": hashlib.sha256(encoded).hexdigest(),
    }
