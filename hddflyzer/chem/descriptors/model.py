# SPDX-License-Identifier: LGPL-3.0-or-later

"""Value objects shared by descriptor catalogs and profile resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class AvailabilityStatus(str, Enum):
    """Whether a descriptor callable is usable by a future engine."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    DEFERRED = "deferred"


class SupportStatus(str, Enum):
    """HDDFlyzer support state, independent of scientific approval."""

    SUPPORTED = "supported"
    CANDIDATE = "candidate"
    DEFERRED = "deferred"
    UNSUPPORTED = "unsupported"


class ImplementationStatus(str, Enum):
    """Evidence state for the registered implementation."""

    NOT_VALIDATED = "not_validated"
    STRUCTURALLY_VERIFIED = "structurally_verified"
    VALIDATED = "validated"


class ScientificStatus(str, Enum):
    """Study-level scientific approval state."""

    NOT_REVIEWED = "not_reviewed"
    PROPOSED = "proposed"
    APPROVED = "approved"


class Dimensionality(str, Enum):
    """Coordinate dependence of a descriptor definition."""

    ONE_D_TWO_D = "1d_2d"
    THREE_D = "3d"
    DERIVED = "derived"
    UNKNOWN = "unknown"


DescriptorCallable = Callable[..., object]


@dataclass(frozen=True)
class DescriptorDefinition:
    """Curated identity and metadata for one descriptor.

    ``availability``, ``implementation_status`` and ``scientific_status`` are
    deliberately separate.  A callable being present does not validate its
    implementation or approve it for a study.
    """

    identifier: str
    output_name: str
    provider: str
    calculator: Optional[DescriptorCallable]
    family: str
    definition: Optional[str]
    source: Optional[str]
    unit_or_convention: Optional[str]
    dimensionality: Dimensionality
    provider_version: Optional[str] = None
    definition_version: str = "1"
    requirements: tuple[str, ...] = ()
    parameter_names: tuple[str, ...] = ()
    support_status: SupportStatus = SupportStatus.CANDIDATE
    availability: AvailabilityStatus = AvailabilityStatus.UNAVAILABLE
    implementation_status: ImplementationStatus = ImplementationStatus.NOT_VALIDATED
    scientific_status: ScientificStatus = ScientificStatus.NOT_REVIEWED
    aliases: tuple[str, ...] = ()
    implementation_reference: Optional[str] = None
    metadata_pending: tuple[str, ...] = ()
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        for field_name in (
            "requirements",
            "parameter_names",
            "aliases",
            "metadata_pending",
        ):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))
        for field_name in ("identifier", "output_name", "provider", "family"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not self.definition_version.strip():
            raise ValueError("definition_version must be a non-empty string")
        if self.provider_version is not None and not self.provider_version.strip():
            raise ValueError("provider_version must be non-empty when supplied")
        if len(set(self.aliases)) != len(self.aliases):
            raise ValueError(f"Descriptor {self.identifier!r} has duplicate aliases")
        if self.identifier in self.aliases:
            raise ValueError("A descriptor identifier cannot also be its alias")
        if self.availability is AvailabilityStatus.AVAILABLE and not callable(
            self.calculator
        ):
            raise ValueError(
                f"Descriptor {self.identifier!r} is marked available without a callable"
            )
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError(
                f"Descriptor {self.identifier!r} has duplicate parameter names"
            )

    def identity_payload(self) -> dict:
        """Return stable, JSON-serializable identity/implementation metadata."""

        return {
            "identifier": self.identifier,
            "output_name": self.output_name,
            "provider": self.provider,
            "provider_version": self.provider_version,
            "definition_version": self.definition_version,
            "family": self.family,
            "definition": self.definition,
            "source": self.source,
            "unit_or_convention": self.unit_or_convention,
            "dimensionality": self.dimensionality.value,
            "requirements": list(self.requirements),
            "parameter_names": list(self.parameter_names),
            "support_status": self.support_status.value,
            "availability": self.availability.value,
            "implementation_status": self.implementation_status.value,
            "scientific_status": self.scientific_status.value,
            "implementation_reference": self.implementation_reference,
            "aliases": list(self.aliases),
        }


@dataclass(frozen=True)
class CatalogIssue:
    """A non-destructive catalog audit finding."""

    kind: str
    reference: str
    descriptor_ids: tuple[str, ...] = field(default_factory=tuple)
    detail: str = ""
