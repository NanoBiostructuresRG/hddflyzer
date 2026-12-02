# SPDX-License-Identifier: LGPL-3.0-or-later

"""Descriptor-provider discovery kept separate from curated definitions."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

INVENTORY_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class ProviderParameterEvidence:
    """Observed callable-signature evidence, never an invocation contract.

    The evidence records only what Python introspection exposes.  Defaults are
    not injected into provider calls, opaque values are not serialized, and an
    unavailable signature remains explicitly unknown.
    """

    molecule_argument: str | None
    known_defaults: tuple[tuple[str, object], ...]
    opaque_defaults: tuple[str, ...]
    required_extra_parameters: tuple[str, ...]
    variadic_parameters: tuple[str, ...]
    signature_available: bool
    non_finite_defaults: tuple[tuple[str, str], ...] = ()
    introspection_error_type: str | None = None

    @property
    def introspection_status(self) -> str:
        return "inspectable" if self.signature_available else "uninspectable"

    def to_dict(self) -> dict:
        """Preserve the Increment 02 expansion-artifact evidence schema."""

        return {
            "catalog_contract": "no configurable parameters exposed",
            "signature_available": self.signature_available,
            "molecule_argument": self.molecule_argument,
            "known_defaults": dict(self.known_defaults),
            "opaque_defaults": list(self.opaque_defaults),
            "required_extra_parameters": list(self.required_extra_parameters),
            "variadic_parameters": list(self.variadic_parameters),
        }

    def to_execution_dict(
        self, exposed_parameter_names: tuple[str, ...]
    ) -> dict[str, object]:
        """Describe signature evidence separately from registered overrides."""

        exposed = tuple(exposed_parameter_names)
        if not self.signature_available:
            contract_status = "unknown_uninspectable"
        elif set(self.required_extra_parameters) - set(exposed):
            contract_status = "unresolved_required_parameters"
        elif (
            self.non_finite_defaults
            or self.opaque_defaults
            or self.variadic_parameters
        ):
            contract_status = "partially_inspected"
        else:
            contract_status = "signature_observed"
        return {
            "introspection_status": self.introspection_status,
            "contract_status": contract_status,
            "evidence_only": True,
            "defaults_injected": False,
            "molecule_argument": self.molecule_argument,
            "known_defaults": dict(self.known_defaults),
            "non_finite_defaults": dict(self.non_finite_defaults),
            "opaque_defaults": list(self.opaque_defaults),
            "required_extra_parameters": list(self.required_extra_parameters),
            "variadic_parameters": list(self.variadic_parameters),
            "registered_parameter_names": list(exposed),
            "introspection_error_type": self.introspection_error_type,
        }


def inspect_provider_parameter_evidence(
    calculator: object | None,
) -> ProviderParameterEvidence:
    """Inspect one provider callable without executing it or inventing defaults."""

    if not callable(calculator):
        return ProviderParameterEvidence(None, (), (), (), (), False)
    try:
        parameters = tuple(inspect.signature(calculator).parameters.values())
    except Exception as exc:  # noqa: BLE001
        return ProviderParameterEvidence(
            None,
            (),
            (),
            (),
            (),
            False,
            introspection_error_type=type(exc).__name__,
        )

    molecule_argument = None
    known_defaults = []
    non_finite_defaults = []
    opaque_defaults = []
    required_extra = []
    variadic = []
    try:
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
            default = parameter.default
            if default is inspect.Parameter.empty:
                required_extra.append(parameter.name)
            elif default is None:
                known_defaults.append((parameter.name, None))
            elif isinstance(default, bool):
                known_defaults.append((parameter.name, bool(default)))
            elif isinstance(default, int):
                known_defaults.append((parameter.name, int(default)))
            elif isinstance(default, float):
                normalized = float(default)
                if math.isnan(normalized):
                    non_finite_defaults.append((parameter.name, "nan"))
                elif math.isinf(normalized):
                    classification = (
                        "positive_infinity"
                        if normalized > 0
                        else "negative_infinity"
                    )
                    non_finite_defaults.append((parameter.name, classification))
                else:
                    known_defaults.append((parameter.name, normalized))
            elif isinstance(default, str):
                known_defaults.append((parameter.name, str(default)))
            else:
                opaque_defaults.append(parameter.name)
    except Exception as exc:  # noqa: BLE001
        return ProviderParameterEvidence(
            None,
            (),
            (),
            (),
            (),
            False,
            introspection_error_type=type(exc).__name__,
        )
    return ProviderParameterEvidence(
        molecule_argument=molecule_argument,
        known_defaults=tuple(known_defaults),
        opaque_defaults=tuple(opaque_defaults),
        required_extra_parameters=tuple(required_extra),
        variadic_parameters=tuple(variadic),
        signature_available=True,
        non_finite_defaults=tuple(non_finite_defaults),
    )


@dataclass(frozen=True)
class RdkitInventoryEntry:
    """One raw entry from ``rdkit.Chem.Descriptors.descList``."""

    name: str
    implementation: str
    available: bool

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "implementation": self.implementation,
            "available": self.available,
        }


@dataclass(frozen=True)
class RdkitInventory:
    """Versioned snapshot of the local RDKit scalar descriptor registry."""

    rdkit_version: str
    entries: tuple[RdkitInventoryEntry, ...]

    @property
    def entry_count(self) -> int:
        return len(self.entries)

    @property
    def unique_name_count(self) -> int:
        return len({entry.name for entry in self.entries})

    @property
    def duplicate_names(self) -> tuple[str, ...]:
        counts = Counter(entry.name for entry in self.entries)
        return tuple(sorted(name for name, count in counts.items() if count > 1))

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self._fingerprint_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _fingerprint_payload(self) -> dict:
        return {
            "rdkit_version": self.rdkit_version,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": INVENTORY_SCHEMA_VERSION,
            "scope": "rdkit.Chem.Descriptors.descList only",
            "interpretation": (
                "Availability does not imply implementation validation or "
                "scientific approval for a profile."
            ),
            "rdkit_version": self.rdkit_version,
            "entry_count": self.entry_count,
            "unique_name_count": self.unique_name_count,
            "duplicate_names": list(self.duplicate_names),
            "inventory_sha256": self.fingerprint,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict) -> RdkitInventory:
        entries = tuple(
            RdkitInventoryEntry(
                name=item["name"],
                implementation=item["implementation"],
                available=bool(item["available"]),
            )
            for item in data["entries"]
        )
        inventory = cls(rdkit_version=data["rdkit_version"], entries=entries)
        expected = data.get("inventory_sha256")
        if expected is not None and expected != inventory.fingerprint:
            raise ValueError("RDKit inventory fingerprint does not match its contents")
        if data.get("entry_count", inventory.entry_count) != inventory.entry_count:
            raise ValueError("RDKit inventory entry count does not match its contents")
        if (
            data.get("unique_name_count", inventory.unique_name_count)
            != inventory.unique_name_count
        ):
            raise ValueError("RDKit inventory unique-name count is inconsistent")
        stored_duplicates = tuple(data.get("duplicate_names", inventory.duplicate_names))
        if stored_duplicates != inventory.duplicate_names:
            raise ValueError("RDKit inventory duplicate-name metadata is inconsistent")
        return inventory


def discover_rdkit_inventory() -> RdkitInventory:
    """Inspect the installed ``Descriptors.descList`` without calculating molecules."""

    from rdkit import rdBase
    from rdkit.Chem import Descriptors

    entries = []
    for name, function in Descriptors.descList:
        module = getattr(function, "__module__", type(function).__module__)
        qualname = getattr(
            function,
            "__qualname__",
            getattr(function, "__name__", type(function).__qualname__),
        )
        entries.append(
            RdkitInventoryEntry(
                name=name,
                implementation=f"{module}:{qualname}",
                available=callable(function),
            )
        )
    return RdkitInventory(rdkit_version=rdBase.rdkitVersion, entries=tuple(entries))


def build_safe_rdkit_registry() -> tuple[dict[str, object], dict[str, str]]:
    """Return unique callable bindings and explicit registry problems.

    Grouping precedes lookup construction so duplicate names are never silently
    collapsed and no arbitrary callable is selected.  This is shared by the
    historical reconciliation and full-catalog registration paths.
    """

    from rdkit.Chem import Descriptors

    grouped: dict[str, list[object]] = defaultdict(list)
    for name, function in Descriptors.descList:
        grouped[name].append(function)

    registry: dict[str, object] = {}
    problems: dict[str, str] = {}
    for name, functions in grouped.items():
        if len(functions) > 1:
            problems[name] = (
                f"duplicate RDKit registry name ({len(functions)} entries)"
            )
        elif not callable(functions[0]):
            problems[name] = "RDKit registry entry is not callable"
        else:
            registry[name] = functions[0]
    return registry, problems


def load_rdkit_inventory(path: str | Path) -> RdkitInventory:
    """Load and validate a stored RDKit inventory artifact."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return RdkitInventory.from_dict(json.load(handle))
