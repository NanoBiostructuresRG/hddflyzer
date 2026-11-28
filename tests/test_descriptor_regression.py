# SPDX-License-Identifier: LGPL-3.0-or-later

"""Integrity tests for the consolidated descriptor regression fixture."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from tests.descriptor_regression import (
    FIXTURE_PATH,
    REFERENCE_CANONICAL_SHA256,
    RegressionFixtureError,
    canonical_json_sha256,
    load_reference_documents,
    reconstruct_reference_documents,
)


FIXTURE_SHA256 = "6341b6f94349beedf9219631273b696bb4df3b36fe7a2061ac72c7184e07ab9a"


@pytest.fixture()
def fixture_document():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_bytes_and_all_four_reconstructions_are_pinned():
    assert hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest() == FIXTURE_SHA256
    reconstructed = load_reference_documents()

    assert tuple(reconstructed) == tuple(REFERENCE_CANONICAL_SHA256)
    assert {
        section_id: canonical_json_sha256(document)
        for section_id, document in reconstructed.items()
    } == REFERENCE_CANONICAL_SHA256
    assert reconstructed["rdkit_inventory"]["inventory_sha256"] == (
        "ccbbbb3cf2aefddb0fbfcf731a770eadd60a9b0e17e72e7b8c0a48bb36b0c308"
    )
    assert reconstructed["legacy_reconciliation"]["reconciliation_sha256"] == (
        "b5b8c77565b0348dbc5fc67fdc765a9c1d16d804ddd33c53479cb9d38b444223"
    )
    assert reconstructed["full_catalog_expansion"]["canonical_content_sha256"] == (
        "64d0833c752d83e66eaab7ba52a0e819d7c6a7385412122170efca31ffce3875"
    )
    assert reconstructed["diagnostic_regression"]["canonical_content_sha256"] == (
        "e26a13a1049af1ea69ec1f6d2454549aff7846b94b72eb42ee85adb89d13e1ca"
    )


def test_repository_json_boundary_is_runtime_config_plus_test_fixture():
    json_paths = sorted(
        path.as_posix()
        for root in (Path("hddflyzer"), Path("tests"))
        for path in root.rglob("*.json")
    )

    assert json_paths == [
        "hddflyzer/config/descriptor_config.json",
        "tests/data/descriptor_regression.json",
    ]


def test_fixture_loads_return_independent_objects():
    first = load_reference_documents()
    second = load_reference_documents()
    first["rdkit_inventory"]["entries"][0]["name"] = "mutated"

    assert second["rdkit_inventory"]["entries"][0]["name"] != "mutated"


def test_fixture_rejects_missing_sections(fixture_document):
    fixture_document["sections"].pop("legacy_reconciliation")

    with pytest.raises(RegressionFixtureError, match="sections keys/order differ"):
        reconstruct_reference_documents(fixture_document)


def test_fixture_rejects_inconsistent_descriptor_order(fixture_document):
    metadata = fixture_document["sections"]["diagnostic_regression"][
        "engine_result"
    ]["descriptor_metadata"]
    metadata[0], metadata[1] = metadata[1], metadata[0]

    with pytest.raises(RegressionFixtureError, match="profile order"):
        reconstruct_reference_documents(fixture_document)


def test_fixture_rejects_incomplete_cell_records(fixture_document):
    cell = fixture_document["sections"]["diagnostic_regression"]["engine_result"][
        "molecules"
    ][0]["descriptor_cells"][0]
    cell.pop("status")

    with pytest.raises(RegressionFixtureError, match="descriptor_cells"):
        reconstruct_reference_documents(fixture_document)


def test_fixture_rejects_conflicting_factored_fields(fixture_document):
    shared = fixture_document["sections"]["diagnostic_regression"]["engine_result"][
        "shared"
    ]
    shared["execution_context"] = deepcopy(shared["environment"])

    with pytest.raises(RegressionFixtureError, match="factored fields"):
        reconstruct_reference_documents(fixture_document)


def test_fixture_rejects_nonfinite_json_constants(tmp_path):
    malformed = tmp_path / "malformed.json"
    malformed.write_text('{"value": NaN}', encoding="utf-8")

    with pytest.raises(RegressionFixtureError, match="non-finite JSON constant"):
        load_reference_documents(malformed)
