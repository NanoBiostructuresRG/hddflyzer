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
    DescriptorRequest,
    DuplicateProfileDescriptorError,
    OutputNameCollisionError,
    ProfileDefinition,
    ProfileResolutionError,
    ProfileStatus,
    ProfileType,
    ResolvedProfile,
    UnsupportedProfileError,
    make_custom_profile,
    resolve_profile,
)
from .providers import (
    RdkitInventory,
    RdkitInventoryEntry,
    discover_rdkit_inventory,
    load_rdkit_inventory,
)

__all__ = [
    "AmbiguousDescriptorError",
    "AvailabilityStatus",
    "BUILTIN_PROFILES",
    "DescriptorCatalog",
    "DescriptorCatalogError",
    "DescriptorDefinition",
    "DescriptorRequest",
    "Dimensionality",
    "DuplicateDescriptorError",
    "DuplicateProfileDescriptorError",
    "ImplementationStatus",
    "IncompatibleRdkitInventoryError",
    "LEGACY_DESCRIPTOR_IDS",
    "ProfileDefinition",
    "OutputNameCollisionError",
    "ProfileResolutionError",
    "ProfileStatus",
    "ProfileType",
    "RdkitInventory",
    "RdkitInventoryEntry",
    "ResolvedProfile",
    "ScientificStatus",
    "SupportStatus",
    "UnknownDescriptorError",
    "UnsupportedProfileError",
    "build_legacy_catalog",
    "build_legacy_definitions",
    "discover_rdkit_inventory",
    "legacy_reconciliation_document",
    "load_rdkit_inventory",
    "make_custom_profile",
    "reconcile_legacy_descriptors",
    "resolve_profile",
    "validate_rdkit_inventory_runtime",
]
