# SPDX-License-Identifier: LGPL-3.0-or-later

"""Reproducible Increment 03 diagnostic evidence for the unified engine."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable

from .engine import (
    DescriptorEngine,
    DescriptorResultStatus,
    ExecutionMode,
    MoleculeInput,
)
from .full_catalog import FullCatalogReconciliation, build_full_catalog_reconciliation
from .profiles import ProfileStatus, build_complete_rdkit_profile, make_custom_profile

DIAGNOSTIC_REPORT_SCHEMA_VERSION = "1.2"
DIAGNOSTIC_PANEL = (
    MoleculeInput("ethanol", "CCO"),
    MoleculeInput("benzene", "c1ccccc1"),
    MoleculeInput("cyclohexane", "C1CCCCC1"),
    MoleculeInput("lactic_acid_stereo_A", "C[C@H](O)C(=O)O"),
    MoleculeInput("lactic_acid_stereo_B", "C[C@@H](O)C(=O)O"),
    MoleculeInput("tetramethylammonium", "C[N+](C)(C)C"),
    MoleculeInput("sodium_acetate", "CC(=O)[O-].[Na+]"),
    MoleculeInput("invalid_smiles", "C1CC"),
)


def _descriptor_coverage(batch) -> list[dict[str, object]]:
    coverage = []
    for index, descriptor_id in enumerate(batch.descriptor_ids):
        cells = [molecule.descriptors[index] for molecule in batch.molecules]
        counts = Counter(cell.status.value for cell in cells)
        errors = sorted(
            {
                (
                    cell.status.value,
                    cell.reason.value,
                    cell.error_type,
                    cell.error_message,
                )
                for cell in cells
                if cell.status
                not in (
                    DescriptorResultStatus.CALCULATED,
                    DescriptorResultStatus.INVALID_MOLECULE,
                )
            },
            key=lambda item: tuple("" if value is None else value for value in item),
        )
        coverage.append(
            {
                "descriptor_id": descriptor_id,
                "output_name": cells[0].output_name,
                "provider": cells[0].provider,
                "status_counts": {
                    status.value: counts.get(status.value, 0)
                    for status in DescriptorResultStatus
                },
                "calculated_zero_count": sum(
                    cell.status is DescriptorResultStatus.CALCULATED
                    and cell.value == 0
                    for cell in cells
                ),
                "observed_failures": [
                    {
                        "status": status,
                        "reason": reason,
                        "error_type": error_type,
                        "error_message": error_message,
                    }
                    for status, reason, error_type, error_message in errors
                ],
            }
        )
    return coverage


def _historical_extra_evidence(
    reconciliation: FullCatalogReconciliation,
) -> dict[str, object]:
    mapped_ids = {item.catalog_id for item in reconciliation.mappings}
    extra_ids = tuple(
        definition.identifier
        for definition in reconciliation.catalog
        if definition.identifier not in mapped_ids
    )
    profile = make_custom_profile(
        extra_ids,
        identifier="historical_nonregistry_diagnostic",
        version="0.1.6-increment03",
        status=ProfileStatus.PROPOSED,
    )
    result = DescriptorEngine(reconciliation.catalog).calculate_molecule(
        "historical_nonregistry_probe",
        "CCO",
        profile,
        mode=ExecutionMode.DIAGNOSTIC,
    )
    return {
        "descriptor_count": len(extra_ids),
        "descriptor_ids": list(extra_ids),
        "status_counts": result.status_counts,
        "cells": [cell.to_dict() for cell in result.descriptors],
    }


def build_increment03_diagnostic_report(
    *,
    reconciliation: FullCatalogReconciliation | None = None,
    source_commit: str = "unknown",
    working_tree_modified_paths: Iterable[str] = (),
) -> dict[str, object]:
    """Evaluate the fixed panel and return deterministic machine evidence.

    ``source_commit`` names the checked-out base.  Modified paths are recorded
    separately because an uncommitted report cannot truthfully be attributed
    to the commit alone.  Neither value is inferred by the calculation engine.
    """

    if reconciliation is None:
        reconciliation = build_full_catalog_reconciliation()
    profile = build_complete_rdkit_profile(reconciliation.inventory)
    batch = DescriptorEngine(reconciliation.catalog).calculate_batch(
        DIAGNOSTIC_PANEL,
        profile,
        mode=ExecutionMode.DIAGNOSTIC,
    )
    modified_paths = tuple(sorted(set(working_tree_modified_paths)))
    core = {
        "schema_version": DIAGNOSTIC_REPORT_SCHEMA_VERSION,
        "artifact_id": "hddflyzer_increment03_descriptor_engine_diagnostic",
        "scope": (
            "Eight-case historical diagnostic panel against the complete scoped "
            "rdkit.Chem.Descriptors.descList profile; no CNR1-Ki data"
        ),
        "interpretation": (
            "Diagnostic success is technical runtime evidence only and does not "
            "promote catalog support, numerical-validation, scientific, or profile states. "
            "Observed calculated zeros are numeric outcomes, not individual scientific "
            "validation."
        ),
        "hash_semantics": (
            "canonical_content_sha256 hashes this object without that field as "
            "sorted compact UTF-8 JSON; it is not a file-byte or callable-bytecode hash."
        ),
        "source_control": {
            "source_commit": source_commit,
            "working_tree_clean": not modified_paths,
            "working_tree_modified_paths": list(modified_paths),
        },
        "engine_result": batch.to_dict(),
        "engine_result_canonical_sha256": batch.canonical_sha256,
        "descriptor_coverage": _descriptor_coverage(batch),
        "historical_nonregistry_nonexecution": _historical_extra_evidence(
            reconciliation
        ),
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


def diagnostic_report_json(report: dict[str, object], *, indent: int = 2) -> str:
    """Serialize a report strictly and deterministically for repository evidence."""

    return json.dumps(
        report,
        sort_keys=True,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
