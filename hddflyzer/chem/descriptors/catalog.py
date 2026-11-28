# SPDX-License-Identifier: LGPL-3.0-or-later

"""Extensible descriptor registration and unambiguous lookup."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator

from .model import AvailabilityStatus, CatalogIssue, DescriptorDefinition


class DescriptorCatalogError(ValueError):
    """Base class for descriptor catalog errors."""


class DuplicateDescriptorError(DescriptorCatalogError):
    """Raised when a stable descriptor identifier is registered twice."""


class UnknownDescriptorError(DescriptorCatalogError):
    """Raised when no descriptor matches a requested reference."""


class AmbiguousDescriptorError(DescriptorCatalogError):
    """Raised when a name or alias identifies multiple descriptors."""


class DescriptorCatalog:
    """Ordered registry of descriptor definitions.

    New providers can add definitions through :meth:`register`; neither this
    class nor profile resolution contains a hard-coded dispatch table.
    """

    def __init__(self, definitions: Iterable[DescriptorDefinition] = ()) -> None:
        self._definitions: dict[str, DescriptorDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: DescriptorDefinition) -> DescriptorDefinition:
        """Register and return ``definition``, preserving insertion order."""

        existing = self._definitions.get(definition.identifier)
        if existing is not None:
            conflict = (
                existing.implementation_reference
                != definition.implementation_reference
                or existing.calculator is not definition.calculator
            )
            suffix = " with a conflicting implementation" if conflict else ""
            raise DuplicateDescriptorError(
                f"Descriptor ID {definition.identifier!r} is already registered{suffix}"
            )
        self._definitions[definition.identifier] = definition
        return definition

    def get(self, identifier: str) -> DescriptorDefinition:
        """Retrieve a descriptor by its stable identifier only."""

        try:
            return self._definitions[identifier]
        except KeyError as exc:
            raise UnknownDescriptorError(
                f"Unknown descriptor ID {identifier!r}"
            ) from exc

    def matches(self, reference: str) -> tuple[DescriptorDefinition, ...]:
        """Return all definitions matching an ID, output name, or alias."""

        return tuple(
            definition
            for definition in self._definitions.values()
            if reference == definition.identifier
            or reference == definition.output_name
            or reference in definition.aliases
        )

    def resolve(self, reference: str) -> DescriptorDefinition:
        """Resolve a descriptor reference, rejecting unknown or ambiguous names."""

        matches = self.matches(reference)
        if not matches:
            raise UnknownDescriptorError(f"Unknown descriptor reference {reference!r}")
        if len(matches) > 1:
            identifiers = ", ".join(item.identifier for item in matches)
            raise AmbiguousDescriptorError(
                f"Ambiguous descriptor reference {reference!r}: {identifiers}"
            )
        return matches[0]

    def audit(self) -> tuple[CatalogIssue, ...]:
        """Report duplicate names/aliases and unavailable implementations."""

        references: dict[str, list[str]] = defaultdict(list)
        issues: list[CatalogIssue] = []
        for definition in self._definitions.values():
            for reference in (
                definition.identifier,
                definition.output_name,
                *definition.aliases,
            ):
                references[reference].append(definition.identifier)
            if definition.availability is not AvailabilityStatus.AVAILABLE:
                issues.append(
                    CatalogIssue(
                        kind="function_not_available",
                        reference=definition.identifier,
                        descriptor_ids=(definition.identifier,),
                        detail=definition.availability.value,
                    )
                )

        for reference, identifiers in references.items():
            unique_ids = tuple(dict.fromkeys(identifiers))
            if len(unique_ids) > 1:
                issues.append(
                    CatalogIssue(
                        kind="duplicate_reference",
                        reference=reference,
                        descriptor_ids=unique_ids,
                        detail="Reference must not be used for profile resolution",
                    )
                )
        return tuple(issues)

    def __iter__(self) -> Iterator[DescriptorDefinition]:
        return iter(self._definitions.values())

    def __len__(self) -> int:
        return len(self._definitions)

    @property
    def identifiers(self) -> tuple[str, ...]:
        """Stable identifiers in deterministic registration order."""

        return tuple(self._definitions)
