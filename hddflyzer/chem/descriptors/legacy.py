# SPDX-License-Identifier: LGPL-3.0-or-later

"""Reconciliation of the 68 historical HDDFlyzer descriptor keys."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

from rdkit import rdBase
from rdkit.Chem import (
    Descriptors,  # noqa: F401 - intentional public binding
    Descriptors3D,
)

from hddflyzer.utils.descriptors import (
    CONSTITUTIONAL,
    ELECTRONIC,
    GEOMETRICAL,
    HDDF,
    HYBRID_BASE,
    TOPOLOGICAL,
)

from .catalog import DescriptorCatalog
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
    build_safe_rdkit_registry,
    discover_rdkit_inventory,
)

LEGACY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("constitutional", tuple(CONSTITUTIONAL)),
    ("topological", tuple(TOPOLOGICAL)),
    ("electronic", tuple(ELECTRONIC)),
    ("geometrical", tuple(GEOMETRICAL)),
    ("derived", tuple(HYBRID_BASE)),
    ("legacy_score", tuple(HDDF)),
)
LEGACY_DESCRIPTOR_IDS = tuple(
    identifier for _, identifiers in LEGACY_GROUPS for identifier in identifiers
)

RDKIT_ALIASES = {
    "MW": "MolWt",
    "Chi2": "Chi2n",
    "Chi3": "Chi3n",
    "Chi4": "Chi4n",
    "QED": "qed",
}
UNSUPPORTED_TOPOLOGICAL = frozenset(
    {"EccentricConnectivityIndex", "Zagreb1", "Zagreb2", "Platt"}
)
THREE_D_DESCRIPTORS = frozenset(GEOMETRICAL)
DERIVED_DESCRIPTORS = frozenset(HYBRID_BASE)
HDDF_CANDIDATES = frozenset(set(HDDF) - {"QED"})


class IncompatibleRdkitInventoryError(ValueError):
    """Raised when an archival inventory is joined to another RDKit runtime."""


@dataclass(frozen=True)
class LegacyReconciliationEntry:
    """How one historical output key maps to the local provider landscape."""

    legacy_id: str
    legacy_group: str
    resolution: str
    provider: str
    provider_version: str | None
    provider_name: str | None
    in_rdkit_desc_list: bool
    callable_available: bool
    support_status: str
    dimensionality: str
    requirements: tuple[str, ...]
    implementation_reference: str | None
    notes: str

    def to_dict(self) -> dict:
        return {
            "legacy_id": self.legacy_id,
            "legacy_group": self.legacy_group,
            "resolution": self.resolution,
            "provider": self.provider,
            "provider_version": self.provider_version,
            "provider_name": self.provider_name,
            "in_rdkit_desc_list": self.in_rdkit_desc_list,
            "callable_available": self.callable_available,
            "support_status": self.support_status,
            "dimensionality": self.dimensionality,
            "requirements": list(self.requirements),
            "implementation_reference": self.implementation_reference,
            "notes": self.notes,
        }


def _legacy_group(identifier: str) -> str:
    for group, identifiers in LEGACY_GROUPS:
        if identifier in identifiers:
            return group
    raise KeyError(identifier)


def _rdkit_registry() -> tuple[dict[str, object], dict[str, str]]:
    """Build a safe lookup without collapsing duplicate or invalid entries."""

    return build_safe_rdkit_registry()


def validate_rdkit_inventory_runtime(
    inventory: RdkitInventory,
    runtime_inventory: RdkitInventory | None = None,
) -> RdkitInventory:
    """Require a supplied inventory to describe the installed live registry."""

    runtime_inventory = runtime_inventory or discover_rdkit_inventory()
    if inventory.rdkit_version != runtime_inventory.rdkit_version:
        raise IncompatibleRdkitInventoryError(
            "RDKit inventory version "
            f"{inventory.rdkit_version!r} does not match installed runtime "
            f"{runtime_inventory.rdkit_version!r}"
        )
    if inventory.fingerprint != runtime_inventory.fingerprint:
        raise IncompatibleRdkitInventoryError(
            "RDKit inventory registry fingerprint does not match the installed runtime"
        )
    return runtime_inventory


def _unavailable_rdkit_definition(
    identifier: str,
    group: str,
    registry_name: str,
    problem: str,
) -> DescriptorDefinition:
    """Preserve a historical ID when its expected RDKit callable is unsafe."""

    aliases = (registry_name,) if registry_name != identifier else ()
    family = "drug_likeness" if identifier == "QED" else group
    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider="rdkit",
        calculator=None,
        family=family,
        definition=None,
        source=f"rdkit.Chem.Descriptors.descList[{registry_name!r}]",
        unit_or_convention=None,
        dimensionality=Dimensionality.ONE_D_TWO_D,
        provider_version=rdBase.rdkitVersion,
        requirements=("molecule_2d",),
        support_status=SupportStatus.UNSUPPORTED,
        availability=AvailabilityStatus.UNAVAILABLE,
        scientific_status=ScientificStatus.NOT_REVIEWED,
        aliases=aliases,
        implementation_reference=f"rdkit.Chem.Descriptors.descList:{registry_name}",
        metadata_pending=("definition", "unit_or_convention", "domain"),
        notes=f"Expected RDKit implementation is unavailable: {problem}.",
    )


def build_legacy_definitions() -> tuple[DescriptorDefinition, ...]:
    """Build curated records while preserving all 68 historical identifiers."""

    registry, registry_problems = _rdkit_registry()
    definitions = []
    for identifier in LEGACY_DESCRIPTOR_IDS:
        group = _legacy_group(identifier)
        # Legacy non-registry formula/helper locators preserve archival identity.
        # They are not callable targets in the current engine; inspect_catalog
        # identifies them explicitly as historical without changing reference hashes.

        if identifier in UNSUPPORTED_TOPOLOGICAL:
            definitions.append(
                DescriptorDefinition(
                    identifier=identifier,
                    output_name=identifier,
                    provider="hddflyzer_legacy",
                    calculator=None,
                    family="topological",
                    definition=None,
                    source=None,
                    unit_or_convention=None,
                    dimensionality=Dimensionality.ONE_D_TWO_D,
                    requirements=("molecule_2d",),
                    support_status=SupportStatus.UNSUPPORTED,
                    availability=AvailabilityStatus.UNAVAILABLE,
                    scientific_status=ScientificStatus.NOT_REVIEWED,
                    implementation_reference=(
                        "hddflyzer.chem.feature_engineering:"
                        "calculate_molecular_descriptors (failed legacy RDKit call)"
                    ),
                    metadata_pending=("definition", "unit_or_convention", "domain"),
                    notes="Legacy API call is unavailable; historical zero fallback is invalid.",
                )
            )
            continue

        if identifier in THREE_D_DESCRIPTORS:
            function = getattr(Descriptors3D, identifier, None)
            function_available = callable(function)
            definitions.append(
                DescriptorDefinition(
                    identifier=identifier,
                    output_name=identifier,
                    provider="rdkit",
                    calculator=function if function_available else None,
                    family="geometrical",
                    definition=None,
                    source=f"rdkit.Chem.Descriptors3D.{identifier}",
                    unit_or_convention=None,
                    dimensionality=Dimensionality.THREE_D,
                    provider_version=rdBase.rdkitVersion,
                    requirements=("conformer_3d",),
                    support_status=(
                        SupportStatus.DEFERRED
                        if function_available
                        else SupportStatus.UNSUPPORTED
                    ),
                    availability=(
                        AvailabilityStatus.DEFERRED
                        if function_available
                        else AvailabilityStatus.UNAVAILABLE
                    ),
                    scientific_status=ScientificStatus.NOT_REVIEWED,
                    implementation_reference=f"rdkit.Chem.Descriptors3D:{identifier}",
                    metadata_pending=("definition", "unit_or_convention", "domain"),
                    notes=(
                        "Requires an explicit conformer contract; execution is deferred."
                        if function_available
                        else "Expected RDKit 3D implementation is unavailable."
                    ),
                )
            )
            continue

        if identifier in DERIVED_DESCRIPTORS:
            definitions.append(
                DescriptorDefinition(
                    identifier=identifier,
                    output_name=identifier,
                    provider="hddflyzer",
                    calculator=None,
                    family="derived",
                    definition=None,
                    source="Legacy formulas in feature_engineering.calculate_molecular_descriptors",
                    unit_or_convention=None,
                    dimensionality=Dimensionality.DERIVED,
                    requirements=("dependent_descriptors",),
                    support_status=SupportStatus.CANDIDATE,
                    availability=AvailabilityStatus.UNAVAILABLE,
                    scientific_status=ScientificStatus.NOT_REVIEWED,
                    implementation_reference=(
                        "hddflyzer.chem.feature_engineering:calculate_molecular_descriptors"
                    ),
                    metadata_pending=("definition", "unit_or_convention", "domain"),
                    notes="Formula exists only in the legacy engine; semantics require review.",
                )
            )
            continue

        if identifier in HDDF_CANDIDATES:
            helper = {
                "LeadLikeness_Score": "_calculate_lead_score",
                "Pharma_Complexity": "_calculate_pharma_complexity",
                "Synthetic_Accessibility": "_calculate_synthetic_accessibility",
                "Desirability_Profile": "_calculate_desirability_profile",
            }[identifier]
            definitions.append(
                DescriptorDefinition(
                    identifier=identifier,
                    output_name=identifier,
                    provider="hddflyzer",
                    calculator=None,
                    family="hddf_candidate",
                    definition=None,
                    source=f"hddflyzer.chem.feature_engineering.{helper}",
                    unit_or_convention=None,
                    dimensionality=Dimensionality.DERIVED,
                    requirements=("dependent_descriptors",),
                    support_status=SupportStatus.CANDIDATE,
                    availability=AvailabilityStatus.UNAVAILABLE,
                    scientific_status=ScientificStatus.NOT_REVIEWED,
                    implementation_reference=f"hddflyzer.chem.feature_engineering:{helper}",
                    metadata_pending=("definition", "unit_or_convention", "domain"),
                    notes="Existing heuristic is inventoried but not validated or newly implemented.",
                )
            )
            continue

        registry_name = RDKIT_ALIASES.get(identifier, identifier)
        function = registry.get(registry_name)
        if not callable(function):
            problem = registry_problems.get(
                registry_name,
                "expected name is missing from the RDKit registry",
            )
            definitions.append(
                _unavailable_rdkit_definition(
                    identifier, group, registry_name, problem
                )
            )
            continue
        aliases = (registry_name,) if registry_name != identifier else ()
        family = "drug_likeness" if identifier == "QED" else group
        definitions.append(
            DescriptorDefinition(
                identifier=identifier,
                output_name=identifier,
                provider="rdkit",
                calculator=function,
                family=family,
                definition=None,
                source=f"rdkit.Chem.Descriptors.descList[{registry_name!r}]",
                unit_or_convention=None,
                dimensionality=Dimensionality.ONE_D_TWO_D,
                provider_version=rdBase.rdkitVersion,
                requirements=("molecule_2d",),
                support_status=SupportStatus.SUPPORTED,
                availability=AvailabilityStatus.AVAILABLE,
                implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
                scientific_status=ScientificStatus.PROPOSED,
                aliases=aliases,
                implementation_reference=(
                    f"rdkit.Chem.Descriptors.descList:{registry_name}"
                ),
                metadata_pending=("definition", "unit_or_convention", "domain"),
                notes="Callable is locally available; scientific validation is not implied.",
            )
        )
    # Facets are documentary annotations joined by stable ID.  They are kept
    # out of the calculation identity payload and do not promote any state.
    from .facets import annotate_definitions

    return annotate_definitions(definitions)


def build_legacy_catalog() -> DescriptorCatalog:
    """Return the default curated catalog for the historical descriptor set."""

    return DescriptorCatalog(build_legacy_definitions())


def reconcile_legacy_descriptors(
    inventory: RdkitInventory | None = None,
) -> tuple[LegacyReconciliationEntry, ...]:
    """Reconcile all historical keys with ``descList`` and external providers."""

    if inventory is None:
        inventory = discover_rdkit_inventory()
    else:
        validate_rdkit_inventory_runtime(inventory)
    raw_names = {entry.name for entry in inventory.entries}
    definitions = {item.identifier: item for item in build_legacy_definitions()}
    rows = []
    for identifier in LEGACY_DESCRIPTOR_IDS:
        definition = definitions[identifier]
        provider_name: str | None = RDKIT_ALIASES.get(identifier, identifier)
        in_desc_list = provider_name in raw_names

        if identifier in UNSUPPORTED_TOPOLOGICAL:
            resolution = "unsupported_legacy_call"
            provider_name = None
        elif identifier in THREE_D_DESCRIPTORS:
            resolution = (
                "rdkit_external_3d_deferred"
                if definition.availability is AvailabilityStatus.DEFERRED
                else "rdkit_external_3d_unavailable"
            )
        elif identifier in DERIVED_DESCRIPTORS:
            resolution = "hddflyzer_derived_pending"
            provider_name = None
        elif identifier in HDDF_CANDIDATES:
            resolution = "hddflyzer_index_pending"
            provider_name = None
        elif definition.availability is AvailabilityStatus.UNAVAILABLE:
            resolution = "rdkit_registry_unavailable"
        elif identifier in RDKIT_ALIASES:
            resolution = "rdkit_registry_alias"
        else:
            resolution = "rdkit_registry_exact"

        rows.append(
            LegacyReconciliationEntry(
                legacy_id=identifier,
                legacy_group=_legacy_group(identifier),
                resolution=resolution,
                provider=definition.provider,
                provider_version=definition.provider_version,
                provider_name=provider_name,
                in_rdkit_desc_list=in_desc_list,
                callable_available=callable(definition.calculator),
                support_status=definition.support_status.value,
                dimensionality=definition.dimensionality.value,
                requirements=definition.requirements,
                implementation_reference=definition.implementation_reference,
                notes=definition.notes or "",
            )
        )
    return tuple(rows)


def legacy_reconciliation_document(
    inventory: RdkitInventory | None = None,
) -> dict:
    """Build a fingerprinted JSON document for the 68-key reconciliation."""

    if inventory is None:
        inventory = discover_rdkit_inventory()
    entries = reconcile_legacy_descriptors(inventory)
    core = {
        "schema_version": "1.0",
        "rdkit_version": inventory.rdkit_version,
        "rdkit_inventory_sha256": inventory.fingerprint,
        "legacy_entry_count": len(entries),
        "resolution_counts": dict(sorted(Counter(row.resolution for row in entries).items())),
        "entries": [entry.to_dict() for entry in entries],
    }
    encoded = json.dumps(
        core, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {**core, "reconciliation_sha256": hashlib.sha256(encoded).hexdigest()}
