# SPDX-License-Identifier: LGPL-3.0-or-later

"""Load and reconstruct the self-contained descriptor regression references."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any


FIXTURE_PATH = Path(__file__).with_name("data") / "descriptor_regression.json"

SECTION_ORDER = (
    "rdkit_inventory",
    "legacy_reconciliation",
    "full_catalog_expansion",
    "diagnostic_regression",
)

REFERENCE_CANONICAL_SHA256 = {
    "rdkit_inventory": (
        "75e257577244ebdc3c837bf0c8a02cb48c6b5cc5c4d90d7d76cd6ccfe577fccc"
    ),
    "legacy_reconciliation": (
        "b0b138162e2db14ed52926af6e1f456b781df2530a2898a7affe88df1567773a"
    ),
    "full_catalog_expansion": (
        "0f62406f9089dba2263d9837edd4513e0b848a0ab18f8bbfd0fc48d5dc636a04"
    ),
    "diagnostic_regression": (
        "42a806a9b31f23bf5b8c7c8817709dac5c18e76324a3bbb0fda452bf8ec68e49"
    ),
}

REFERENCE_SOURCE_SHA256 = {
    "rdkit_inventory": (
        "21b46a406de141876aee08c50c083e514d919e0de3b7c136c8c8db1848b80a8b"
    ),
    "legacy_reconciliation": (
        "97360fd07b78d2a7addde069aa6682fb6be48554c3d4e601a0a742a676d5d0d9"
    ),
    "full_catalog_expansion": (
        "e5b6942f33c6b466e05cff745402e935ae79de313922bb0a1f78267275bea413"
    ),
    "diagnostic_regression": (
        "6067c54137515aaccc63fbec630299635df665ec99a10a9a4361cffa21262ca0"
    ),
}

REFERENCE_GIT_BLOB_IDS = {
    "rdkit_inventory": "2a6a9bd842e2ab62598249e1adf3d283b66f5634",
    "legacy_reconciliation": "e072310b7e5ac79672d89e6247868edf5cb89bbf",
    "full_catalog_expansion": "f84313ea50d696a7c63848c53489eb682180de5b",
    "diagnostic_regression": "b55da3c2cd1bc57b7a02de24baefba6117cf293f",
}

DESCRIPTOR_METADATA_FIELDS = (
    "catalog_state",
    "definition_version",
    "descriptor_id",
    "implementation_reference",
    "output_name",
    "parameter_overrides",
    "parameters",
    "provider",
    "provider_parameter_evidence",
    "provider_version",
    "unmet_requirements",
)

DESCRIPTOR_CELL_FIELDS = (
    "diagnostic_execution",
    "error",
    "invocation",
    "reason",
    "status",
    "value",
)

EXECUTION_CONTEXT_FIELDS = (
    "catalog",
    "environment",
    "execution_mode",
    "parsing_policy",
    "profile",
    "schema_version",
)


class RegressionFixtureError(ValueError):
    """Raised when the test-only regression fixture violates its schema."""


def _reject_nonfinite(value: str) -> None:
    raise RegressionFixtureError(f"non-finite JSON constant is forbidden: {value}")


def canonical_json_sha256(document: Any) -> str:
    """Return the strict, sorted compact-JSON digest used for reconstruction."""

    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_exact_keys(
    mapping: dict[str, Any], expected: tuple[str, ...], location: str
) -> None:
    actual = tuple(mapping)
    if actual != expected:
        raise RegressionFixtureError(
            f"{location} keys/order differ: expected {expected!r}, got {actual!r}"
        )


def _validate_source(section_id: str, source: dict[str, Any]) -> None:
    _require_exact_keys(
        source,
        (
            "repository_path",
            "byte_count",
            "sha256",
            "git_blob_id",
            "full_document_canonical_json_sha256",
        ),
        f"sections.{section_id}.source",
    )
    if source["sha256"] != REFERENCE_SOURCE_SHA256[section_id]:
        raise RegressionFixtureError(f"{section_id} source SHA-256 differs")
    if source["git_blob_id"] != REFERENCE_GIT_BLOB_IDS[section_id]:
        raise RegressionFixtureError(f"{section_id} Git blob ID differs")
    if (
        source["full_document_canonical_json_sha256"]
        != REFERENCE_CANONICAL_SHA256[section_id]
    ):
        raise RegressionFixtureError(f"{section_id} canonical provenance differs")


def _reconstruct_diagnostic(section: dict[str, Any]) -> dict[str, Any]:
    _require_exact_keys(
        section,
        ("source", "normalization", "report", "engine_result"),
        "sections.diagnostic_regression",
    )
    normalization = section["normalization"]
    _require_exact_keys(
        normalization,
        (
            "descriptor_metadata_fields",
            "descriptor_cell_fields",
            "execution_context_fields",
            "descriptor_count",
            "molecule_count",
        ),
        "sections.diagnostic_regression.normalization",
    )
    if tuple(normalization["descriptor_metadata_fields"]) != DESCRIPTOR_METADATA_FIELDS:
        raise RegressionFixtureError("descriptor metadata-field contract differs")
    if tuple(normalization["descriptor_cell_fields"]) != DESCRIPTOR_CELL_FIELDS:
        raise RegressionFixtureError("descriptor cell-field contract differs")
    if tuple(normalization["execution_context_fields"]) != EXECUTION_CONTEXT_FIELDS:
        raise RegressionFixtureError("execution-context contract differs")

    normalized_engine = section["engine_result"]
    _require_exact_keys(
        normalized_engine,
        ("shared", "descriptor_metadata", "molecules"),
        "sections.diagnostic_regression.engine_result",
    )
    shared = deepcopy(normalized_engine["shared"])
    if "execution_context" in shared or "molecules" in shared:
        raise RegressionFixtureError("shared engine data contains factored fields")

    metadata = normalized_engine["descriptor_metadata"]
    molecules = normalized_engine["molecules"]
    if len(metadata) != normalization["descriptor_count"]:
        raise RegressionFixtureError("descriptor metadata count differs")
    if len(molecules) != normalization["molecule_count"]:
        raise RegressionFixtureError("molecule count differs")

    descriptor_ids = []
    for index, item in enumerate(metadata):
        _require_exact_keys(
            item,
            DESCRIPTOR_METADATA_FIELDS,
            f"descriptor_metadata[{index}]",
        )
        descriptor_ids.append(item["descriptor_id"])
    if len(set(descriptor_ids)) != len(descriptor_ids):
        raise RegressionFixtureError("descriptor metadata IDs are not unique")

    profile_ids = [
        item["descriptor_id"] for item in shared["profile"]["descriptors"]
    ]
    if descriptor_ids != profile_ids:
        raise RegressionFixtureError("descriptor order conflicts with profile order")

    reconstructed_molecules = []
    for molecule_index, normalized_molecule in enumerate(molecules):
        molecule = deepcopy(normalized_molecule)
        try:
            cells = molecule.pop("descriptor_cells")
        except KeyError as error:
            raise RegressionFixtureError(
                f"molecule[{molecule_index}] lacks descriptor_cells"
            ) from error
        if "descriptors" in molecule:
            raise RegressionFixtureError(
                f"molecule[{molecule_index}] contains conflicting descriptors"
            )
        if len(cells) != len(metadata):
            raise RegressionFixtureError(
                f"molecule[{molecule_index}] descriptor-cell count differs"
            )
        descriptors = []
        for cell_index, (metadata_item, cell) in enumerate(zip(metadata, cells)):
            _require_exact_keys(
                cell,
                DESCRIPTOR_CELL_FIELDS,
                f"molecule[{molecule_index}].descriptor_cells[{cell_index}]",
            )
            descriptors.append({**deepcopy(metadata_item), **deepcopy(cell)})
        molecule["descriptors"] = descriptors
        reconstructed_molecules.append(molecule)

    shared["execution_context"] = {
        field: deepcopy(shared[field]) for field in EXECUTION_CONTEXT_FIELDS
    }
    shared["molecules"] = reconstructed_molecules
    report = deepcopy(section["report"])
    if "engine_result" in report:
        raise RegressionFixtureError("report contains conflicting engine_result")
    report["engine_result"] = shared
    return report


def reconstruct_reference_documents(
    fixture: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Validate a fixture and reconstruct four independent reference documents."""

    _require_exact_keys(
        fixture,
        ("schema_version", "fixture_id", "source_commit", "section_order", "sections"),
        "fixture",
    )
    if fixture["schema_version"] != "1.0":
        raise RegressionFixtureError("unsupported fixture schema_version")
    if fixture["fixture_id"] != "hddflyzer.descriptor_regression":
        raise RegressionFixtureError("unexpected fixture_id")
    if fixture["source_commit"] != "86dbe22c2a6f1bfe05049384b98204391c0ee467":
        raise RegressionFixtureError("unexpected fixture source_commit")
    if tuple(fixture["section_order"]) != SECTION_ORDER:
        raise RegressionFixtureError("fixture section order differs")
    sections = fixture["sections"]
    _require_exact_keys(sections, SECTION_ORDER, "sections")

    reconstructed = {}
    for section_id in SECTION_ORDER:
        section = sections[section_id]
        if section_id == "diagnostic_regression":
            document = _reconstruct_diagnostic(section)
        else:
            _require_exact_keys(
                section,
                ("source", "document"),
                f"sections.{section_id}",
            )
            document = deepcopy(section["document"])
        _validate_source(section_id, section["source"])
        if canonical_json_sha256(document) != REFERENCE_CANONICAL_SHA256[section_id]:
            raise RegressionFixtureError(f"{section_id} reconstruction differs")
        reconstructed[section_id] = document
    return reconstructed


def load_reference_documents(
    path: Path = FIXTURE_PATH,
) -> dict[str, dict[str, Any]]:
    """Load strict JSON and return independently allocated reconstructed documents."""

    try:
        fixture = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise RegressionFixtureError(f"cannot load regression fixture: {error}") from error
    return reconstruct_reference_documents(fixture)
