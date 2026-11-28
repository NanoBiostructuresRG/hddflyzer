# SPDX-License-Identifier: LGPL-3.0-or-later

"""Six molecular-representation profiles and deterministic resolution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Iterable

from .catalog import DescriptorCatalog
from .legacy import build_legacy_catalog
from .model import (
    AvailabilityStatus,
    DescriptorDefinition,
    Dimensionality,
    SupportStatus,
)


class ProfileType(str, Enum):
    """The six approved representation-profile classes."""

    RDKIT_2D = "rdkit_2d"
    PHYSICOCHEMICAL = "physicochemical"
    TOPOLOGICAL = "topological"
    THREE_D = "3d"
    HDDF = "hddf"
    CUSTOM = "custom"


class ProfileStatus(str, Enum):
    """Lifecycle state of a concrete profile configuration."""

    EXECUTABLE = "executable"
    PROPOSED = "proposed"
    PENDING = "pending"
    DEFERRED = "deferred"


class ProfileResolutionError(ValueError):
    """Base class for invalid profile configurations."""


class DuplicateProfileDescriptorError(ProfileResolutionError):
    """Raised when two references resolve to the same stable descriptor ID."""


class UnsupportedProfileError(ProfileResolutionError):
    """Raised when a requested executable configuration cannot be executed."""


class OutputNameCollisionError(ProfileResolutionError):
    """Raised when distinct IDs would produce the same output column."""


class ProfileProvenanceError(ProfileResolutionError):
    """Raised when a bound profile is resolved against another catalog origin."""


@dataclass(frozen=True)
class _FrozenJSONMapping(Mapping):
    """Immutable snapshot of a JSON object used in descriptor parameters."""

    _items: tuple[tuple[str, object], ...]

    def __getitem__(self, key):
        for item_key, value in self._items:
            if item_key == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (key for key, _ in self._items)

    def __len__(self):
        return len(self._items)


def _snapshot_json(value, path: str):
    """Return an immutable finite-JSON snapshot or reject ``value``."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        return value
    if isinstance(value, Mapping):
        items = []
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} contains a non-string object key")
            items.append((key, _snapshot_json(nested, f"{path}.{key}")))
        return _FrozenJSONMapping(tuple(sorted(items)))
    if isinstance(value, (list, tuple)):
        return tuple(
            _snapshot_json(nested, f"{path}[{index}]")
            for index, nested in enumerate(value)
        )
    raise ValueError(
        f"{path} has unsupported non-JSON value type {type(value).__name__}"
    )


def _json_payload(value):
    """Convert an immutable parameter snapshot to ordinary JSON containers."""

    if isinstance(value, _FrozenJSONMapping):
        return {key: _json_payload(nested) for key, nested in value._items}
    if isinstance(value, tuple):
        return [_json_payload(nested) for nested in value]
    return value


def materialize_parameters(
    parameters: tuple[tuple[str, object], ...],
) -> dict[str, object]:
    """Return a fresh ordinary-JSON mapping for a parameter snapshot.

    Profile requests retain immutable snapshots so callers cannot mutate a
    resolved configuration.  Calculation providers, however, must receive
    fresh ``dict``/``list`` objects on every invocation.  This helper is the
    shared boundary between those two representations.
    """

    return {name: _json_payload(value) for name, value in parameters}


@dataclass(frozen=True)
class DescriptorRequest:
    """One ordered descriptor reference and its configuration parameters."""

    reference: str
    parameters: tuple[tuple[str, object], ...] = ()
    rationale: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("Descriptor reference must be a non-empty string")
        if not isinstance(self.rationale, str):
            raise ValueError("Descriptor rationale must be a string")

        raw_parameters = (
            tuple(self.parameters.items())
            if isinstance(self.parameters, Mapping)
            else tuple(self.parameters)
        )
        names = set()
        snapshot = []
        for item in raw_parameters:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Descriptor parameters must contain name/value pairs")
            name, value = item
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Descriptor parameter names must be non-empty strings")
            if name in names:
                raise ValueError(f"Duplicate descriptor parameter {name!r}")
            names.add(name)
            snapshot.append((name, _snapshot_json(value, f"parameter {name!r}")))
        object.__setattr__(self, "parameters", tuple(sorted(snapshot)))

    @classmethod
    def create(
        cls,
        reference: str,
        parameters: Mapping[str, object] | None = None,
        rationale: str = "",
    ) -> "DescriptorRequest":
        return cls(
            reference=reference,
            parameters=parameters if parameters is not None else (),
            rationale=rationale,
        )


@dataclass(frozen=True)
class ProfileProvenance:
    """Inspectable origin contract for a catalog-bound profile configuration."""

    provider: str
    provider_version: str
    registry_inventory_sha256: str
    registry_name_count: int
    catalog_canonical_sha256: str
    catalog_definition_count: int

    def __post_init__(self) -> None:
        for field_name in (
            "provider",
            "provider_version",
            "registry_inventory_sha256",
            "catalog_canonical_sha256",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Profile provenance {field_name} must be non-empty")
        for field_name in ("registry_name_count", "catalog_definition_count"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"Profile provenance {field_name} cannot be negative")

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "provider_version": self.provider_version,
            "registry_inventory_sha256": self.registry_inventory_sha256,
            "registry_name_count": self.registry_name_count,
            "catalog_canonical_sha256": self.catalog_canonical_sha256,
            "catalog_definition_count": self.catalog_definition_count,
        }


@dataclass(frozen=True)
class ProfileDefinition:
    """Versioned, ordered selection configuration."""

    identifier: str
    profile_type: ProfileType
    version: str
    status: ProfileStatus
    members: tuple[DescriptorRequest, ...]
    description: str
    provenance: ProfileProvenance | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", tuple(self.members))
        for field_name in ("identifier", "version", "description"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Profile {field_name} must be a non-empty string")


@dataclass(frozen=True)
class ResolvedDescriptor:
    definition: DescriptorDefinition
    parameters: tuple[tuple[str, object], ...]
    rationale: str


@dataclass(frozen=True)
class ResolvedProfile:
    """Unambiguous profile result with a stable configuration fingerprint."""

    definition: ProfileDefinition
    descriptors: tuple[ResolvedDescriptor, ...]
    fingerprint: str
    executable: bool

    @property
    def descriptor_ids(self) -> tuple[str, ...]:
        return tuple(item.definition.identifier for item in self.descriptors)


RDKIT_2D_IDS = (
    "BalabanJ", "BertzCT", "Chi0", "Chi0v", "Chi1", "Chi1v", "Chi2",
    "Chi2v", "Chi3", "Chi3v", "Chi4", "Chi4v", "FractionCSP3",
    "HallKierAlpha", "HeavyAtomCount", "HeavyAtomMolWt", "Ipc", "Kappa1",
    "Kappa2", "Kappa3", "LabuteASA", "MW", "MaxAbsPartialCharge",
    "MaxPartialCharge", "MinAbsPartialCharge", "MinPartialCharge", "MolLogP",
    "MolMR", "NHOHCount", "NOCount", "NumAliphaticRings",
    "NumAromaticRings", "NumHAcceptors", "NumHDonors", "NumHeteroatoms",
    "NumHeterocycles", "NumRadicalElectrons", "NumRotatableBonds",
    "NumSaturatedRings", "NumValenceElectrons", "PEOE_VSA1", "PEOE_VSA2",
    "RingCount", "SMR_VSA1", "SMR_VSA2", "SlogP_VSA1", "SlogP_VSA2", "TPSA",
)

PHYSICOCHEMICAL_IDS = (
    "MW", "HeavyAtomMolWt", "HeavyAtomCount", "MolLogP", "MolMR", "TPSA",
    "LabuteASA", "NumHDonors", "NumHAcceptors", "NHOHCount", "NOCount",
    "NumHeteroatoms", "NumRotatableBonds", "FractionCSP3",
    "MaxPartialCharge", "MinPartialCharge", "MaxAbsPartialCharge",
    "MinAbsPartialCharge", "PEOE_VSA1", "PEOE_VSA2", "SMR_VSA1", "SMR_VSA2",
    "SlogP_VSA1", "SlogP_VSA2",
)

TOPOLOGICAL_IDS = (
    "BalabanJ", "BertzCT", "Chi0", "Chi1", "Chi2", "Chi3", "Chi4",
    "Chi0v", "Chi1v", "Chi2v", "Chi3v", "Chi4v", "Kappa1", "Kappa2",
    "Kappa3", "Ipc", "RingCount", "NumAliphaticRings", "NumAromaticRings",
    "NumSaturatedRings", "NumHeterocycles",
)

THREE_D_IDS = ("PMI1", "PMI2", "PMI3", "NPR1", "NPR2")
HDDF_IDS = (
    "LeadLikeness_Score",
    "Pharma_Complexity",
    "Synthetic_Accessibility",
    "Desirability_Profile",
)
COMPLETE_RDKIT_PROFILE_ID = "rdkit_2d_complete_registry"


def _requests(ids: Iterable[str], rationale: str) -> tuple[DescriptorRequest, ...]:
    return tuple(DescriptorRequest.create(identifier, rationale=rationale) for identifier in ids)


BUILTIN_PROFILES: dict[str, ProfileDefinition] = {
    ProfileType.RDKIT_2D.value: ProfileDefinition(
        identifier=ProfileType.RDKIT_2D.value,
        profile_type=ProfileType.RDKIT_2D,
        version="0.1-proposal",
        status=ProfileStatus.PROPOSED,
        members=_requests(
            RDKIT_2D_IDS,
            "Callable 1D/2D legacy candidate present in the local RDKit registry; not scientifically approved.",
        ),
        description="Explicit 48-member proposal; the full raw RDKit inventory remains separate.",
    ),
    ProfileType.PHYSICOCHEMICAL.value: ProfileDefinition(
        identifier=ProfileType.PHYSICOCHEMICAL.value,
        profile_type=ProfileType.PHYSICOCHEMICAL,
        version="0.1-proposal",
        status=ProfileStatus.PROPOSED,
        members=_requests(
            PHYSICOCHEMICAL_IDS,
            "Physicochemical property candidate from the prior 1D/2D review; definition, units/domain, and study approval remain under review.",
        ),
        description="Provider-independent physicochemical selection proposal.",
    ),
    ProfileType.TOPOLOGICAL.value: ProfileDefinition(
        identifier=ProfileType.TOPOLOGICAL.value,
        profile_type=ProfileType.TOPOLOGICAL,
        version="0.1-proposal",
        status=ProfileStatus.PROPOSED,
        members=_requests(
            TOPOLOGICAL_IDS,
            "Molecular-graph property candidate; the four failed legacy implementations are deliberately excluded.",
        ),
        description="Provider-independent molecular-graph selection proposal.",
    ),
    ProfileType.THREE_D.value: ProfileDefinition(
        identifier=ProfileType.THREE_D.value,
        profile_type=ProfileType.THREE_D,
        version="0.1-deferred",
        status=ProfileStatus.DEFERRED,
        members=_requests(
            THREE_D_IDS,
            "Conformer-dependent descriptor deferred until an explicit conformer contract exists.",
        ),
        description="Recognized but non-executable; no conformers are generated in v0.1.6.",
    ),
    ProfileType.HDDF.value: ProfileDefinition(
        identifier=ProfileType.HDDF.value,
        profile_type=ProfileType.HDDF,
        version="0.1-pending",
        status=ProfileStatus.PENDING,
        members=_requests(
            HDDF_IDS,
            "Existing HDDFlyzer heuristic inventoried as a candidate pending definition and validation.",
        ),
        description="HDDFlyzer-specific candidates; RDKit QED is intentionally not an HDDF index.",
    ),
    ProfileType.CUSTOM.value: ProfileDefinition(
        identifier=ProfileType.CUSTOM.value,
        profile_type=ProfileType.CUSTOM,
        version="0.1-template",
        status=ProfileStatus.PROPOSED,
        members=(),
        description="Template for an explicit investigator-selected ordered configuration.",
    ),
}


def build_complete_rdkit_profile(inventory=None) -> ProfileDefinition:
    """Build the explicit non-default proposal for the complete live registry.

    Known conformer-dependent definitions are excluded rather than represented
    as 1D/2D compatible.  Every exclusion is reconciled in the expansion report;
    definitions with unresolved coordinate requirements remain visible as
    candidates and cannot become executable through this PROPOSED profile.
    """

    from .full_catalog import (
        build_full_catalog_reconciliation,
        catalog_canonical_fingerprint,
    )

    reconciliation = build_full_catalog_reconciliation(inventory)
    members = []
    for mapping in reconciliation.mappings:
        definition = mapping.definition
        if (
            definition.dimensionality is Dimensionality.THREE_D
            or "conformer_3d" in definition.requirements
        ):
            continue
        members.append(
            DescriptorRequest.create(
                mapping.registry_name,
                rationale=(
                    "Complete rdkit.Chem.Descriptors.descList candidate; callable "
                    "registration does not imply numerical validation, scientific "
                    "approval, or a resolved coordinate/parameter contract."
                ),
            )
        )
    return ProfileDefinition(
        identifier=COMPLETE_RDKIT_PROFILE_ID,
        profile_type=ProfileType.RDKIT_2D,
        version=f"{reconciliation.inventory.rdkit_version}-registry-proposal.1",
        status=ProfileStatus.PROPOSED,
        members=tuple(members),
        description=(
            "Complete scoped RDKit descList proposal; separately versioned, "
            "non-default and non-executable."
        ),
        provenance=ProfileProvenance(
            provider="rdkit",
            provider_version=reconciliation.inventory.rdkit_version,
            registry_inventory_sha256=reconciliation.inventory.fingerprint,
            registry_name_count=reconciliation.inventory.unique_name_count,
            catalog_canonical_sha256=catalog_canonical_fingerprint(
                reconciliation.catalog
            ),
            catalog_definition_count=len(reconciliation.catalog),
        ),
    )


def make_custom_profile(
    references: Iterable[str | DescriptorRequest],
    *,
    identifier: str = "custom",
    version: str = "0.1-proposal",
    status: ProfileStatus = ProfileStatus.PROPOSED,
) -> ProfileDefinition:
    """Create an explicit custom selection without changing descriptor definitions."""

    members = tuple(
        item if isinstance(item, DescriptorRequest) else DescriptorRequest.create(item)
        for item in references
    )
    return ProfileDefinition(
        identifier=identifier,
        profile_type=ProfileType.CUSTOM,
        version=version,
        status=status,
        members=members,
        description="Investigator-specified ordered descriptor configuration.",
    )


def resolve_profile(
    profile: str | ProfileDefinition,
    catalog: DescriptorCatalog | None = None,
    *,
    require_executable: bool = False,
    capabilities: frozenset[str] = frozenset({"molecule_2d"}),
) -> ResolvedProfile:
    """Resolve references once, preserving order and rejecting silent fallbacks."""

    if catalog is None:
        catalog = build_legacy_catalog()
    if isinstance(profile, str):
        try:
            profile = BUILTIN_PROFILES[profile]
        except KeyError as exc:
            raise ProfileResolutionError(f"Unknown profile {profile!r}") from exc

    if profile.provenance is not None:
        provenance = profile.provenance
        provider_versions = {
            definition.provider_version
            for definition in catalog
            if definition.provider == provenance.provider
            and definition.provider_version is not None
        }
        if provider_versions != {provenance.provider_version}:
            found = ", ".join(sorted(provider_versions)) or "none"
            raise ProfileProvenanceError(
                f"Profile {profile.identifier!r} is bound to "
                f"{provenance.provider} {provenance.provider_version!r}, but the "
                f"catalog declares provider version(s): {found}. Rebuild the "
                "complete-registry profile from this catalog's live inventory."
            )

        from .full_catalog import catalog_canonical_fingerprint

        actual_catalog_sha256 = catalog_canonical_fingerprint(catalog)
        if (
            len(catalog) != provenance.catalog_definition_count
            or actual_catalog_sha256 != provenance.catalog_canonical_sha256
        ):
            raise ProfileProvenanceError(
                f"Profile {profile.identifier!r} catalog provenance mismatch: "
                f"expected {provenance.catalog_definition_count} definitions and "
                f"catalog SHA-256 {provenance.catalog_canonical_sha256}, found "
                f"{len(catalog)} definitions and {actual_catalog_sha256}. Rebuild "
                "the complete-registry profile explicitly from the current live "
                "inventory and catalog."
            )

    if profile.status is ProfileStatus.EXECUTABLE and not profile.members:
        raise UnsupportedProfileError(
            f"Profile {profile.identifier!r} is executable but has no members"
        )
    if require_executable and profile.status is not ProfileStatus.EXECUTABLE:
        raise UnsupportedProfileError(
            f"Profile {profile.identifier!r} is {profile.status.value}, not executable"
        )

    resolved = []
    seen_ids: set[str] = set()
    output_names: dict[str, str] = {}
    all_executable = profile.status is ProfileStatus.EXECUTABLE
    for request in profile.members:
        definition = catalog.resolve(request.reference)
        if definition.identifier in seen_ids:
            raise DuplicateProfileDescriptorError(
                f"Profile {profile.identifier!r} selects descriptor "
                f"{definition.identifier!r} more than once"
            )
        seen_ids.add(definition.identifier)

        previous_id = output_names.get(definition.output_name)
        if previous_id is not None and previous_id != definition.identifier:
            raise OutputNameCollisionError(
                f"Profile {profile.identifier!r} maps descriptors {previous_id!r} "
                f"and {definition.identifier!r} to output name "
                f"{definition.output_name!r}"
            )
        output_names[definition.output_name] = definition.identifier

        supplied = {name for name, _ in request.parameters}
        unknown_parameters = supplied - set(definition.parameter_names)
        if unknown_parameters:
            names = ", ".join(sorted(unknown_parameters))
            raise ProfileResolutionError(
                f"Descriptor {definition.identifier!r} has unknown parameters: {names}"
            )

        missing_capabilities = set(definition.requirements) - set(capabilities)
        descriptor_executable = (
            definition.support_status is SupportStatus.SUPPORTED
            and definition.availability is AvailabilityStatus.AVAILABLE
            and callable(definition.calculator)
            and not missing_capabilities
        )
        all_executable = all_executable and descriptor_executable
        if require_executable and not descriptor_executable:
            reason = []
            if definition.support_status is not SupportStatus.SUPPORTED:
                reason.append(f"support={definition.support_status.value}")
            if definition.availability is not AvailabilityStatus.AVAILABLE:
                reason.append(f"availability={definition.availability.value}")
            if not callable(definition.calculator):
                reason.append("callable=missing")
            if missing_capabilities:
                reason.append(
                    "missing_requirements=" + ",".join(sorted(missing_capabilities))
                )
            raise UnsupportedProfileError(
                f"Descriptor {definition.identifier!r} is not executable "
                f"({'; '.join(reason)})"
            )

        resolved.append(
            ResolvedDescriptor(
                definition=definition,
                parameters=request.parameters,
                rationale=request.rationale,
            )
        )

    profile_payload = {
        "identifier": profile.identifier,
        "profile_type": profile.profile_type.value,
        "version": profile.version,
        "status": profile.status.value,
    }
    if profile.provenance is not None:
        profile_payload["provenance"] = profile.provenance.to_dict()

    payload = {
        "schema_version": "1.0",
        "profile": profile_payload,
        "descriptors": [
            {
                "definition": item.definition.identity_payload(),
                "parameters": materialize_parameters(item.parameters),
            }
            for item in resolved
        ],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return ResolvedProfile(
        definition=profile,
        descriptors=tuple(resolved),
        fingerprint=hashlib.sha256(encoded).hexdigest(),
        executable=all_executable,
    )
