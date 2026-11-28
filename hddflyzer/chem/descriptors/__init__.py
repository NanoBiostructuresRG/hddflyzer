# SPDX-License-Identifier: LGPL-3.0-or-later

"""Descriptor catalog and representation profiles for HDDFlyzer.

This package does not implement or integrate the unified calculation engine.
It separates raw provider discovery, curated descriptor definitions, catalog
registration, and profile selection so that the engine can be added in a
later reviewed increment.
"""

from .catalog import (
    AmbiguousDescriptorError,
    DescriptorCatalog,
    DescriptorCatalogError,
    DuplicateDescriptorError,
    UnknownDescriptorError,
)
from .legacy import (
    IncompatibleRdkitInventoryError,
    LEGACY_DESCRIPTOR_IDS,
    build_legacy_catalog,
    build_legacy_definitions,
    legacy_reconciliation_document,
    reconcile_legacy_descriptors,
    validate_rdkit_inventory_runtime,
)
from .full_catalog import (
    FullCatalogCollisionError,
    FullCatalogError,
    FullCatalogReconciliation,
    RegistryCatalogMapping,
    build_full_catalog,
    build_full_catalog_reconciliation,
    catalog_canonical_fingerprint,
    full_catalog_expansion_document,
)
from .model import (
    AvailabilityStatus,
    DescriptorDefinition,
    Dimensionality,
    ImplementationStatus,
    ScientificStatus,
    SupportStatus,
)
from .profiles import (
    BUILTIN_PROFILES,
    COMPLETE_RDKIT_PROFILE_ID,
    DescriptorRequest,
    DuplicateProfileDescriptorError,
    OutputNameCollisionError,
    ProfileDefinition,
    ProfileProvenance,
    ProfileProvenanceError,
    ProfileResolutionError,
    ProfileStatus,
    ProfileType,
    ResolvedProfile,
    UnsupportedProfileError,
    build_complete_rdkit_profile,
    make_custom_profile,
    resolve_profile,
)
from .providers import (
    RdkitInventory,
    RdkitInventoryEntry,
    build_safe_rdkit_registry,
    discover_rdkit_inventory,
    load_rdkit_inventory,
)

__all__ = [
    "AmbiguousDescriptorError",
    "AvailabilityStatus",
    "BUILTIN_PROFILES",
    "COMPLETE_RDKIT_PROFILE_ID",
    "DescriptorCatalog",
    "DescriptorCatalogError",
    "DescriptorDefinition",
    "DescriptorRequest",
    "Dimensionality",
    "DuplicateDescriptorError",
    "DuplicateProfileDescriptorError",
    "FullCatalogCollisionError",
    "FullCatalogError",
    "FullCatalogReconciliation",
    "ImplementationStatus",
    "IncompatibleRdkitInventoryError",
    "LEGACY_DESCRIPTOR_IDS",
    "ProfileDefinition",
    "ProfileProvenance",
    "ProfileProvenanceError",
    "OutputNameCollisionError",
    "ProfileResolutionError",
    "ProfileStatus",
    "ProfileType",
    "RdkitInventory",
    "RdkitInventoryEntry",
    "RegistryCatalogMapping",
    "ResolvedProfile",
    "ScientificStatus",
    "SupportStatus",
    "UnknownDescriptorError",
    "UnsupportedProfileError",
    "build_complete_rdkit_profile",
    "build_full_catalog",
    "build_full_catalog_reconciliation",
    "build_legacy_catalog",
    "build_legacy_definitions",
    "build_safe_rdkit_registry",
    "catalog_canonical_fingerprint",
    "discover_rdkit_inventory",
    "legacy_reconciliation_document",
    "load_rdkit_inventory",
    "make_custom_profile",
    "full_catalog_expansion_document",
    "reconcile_legacy_descriptors",
    "resolve_profile",
    "validate_rdkit_inventory_runtime",
]
