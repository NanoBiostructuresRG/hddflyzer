# SPDX-License-Identifier: LGPL-3.0-or-later

"""Catalog, provider-inventory, and legacy-reconciliation tests."""

import json
import hashlib
from dataclasses import replace

import pytest

from hddflyzer.chem.descriptors import legacy as legacy_module
from hddflyzer.chem.descriptors import (
    AmbiguousDescriptorError,
    AvailabilityStatus,
    DescriptorCatalog,
    DescriptorDefinition,
    Dimensionality,
    DuplicateDescriptorError,
    ImplementationStatus,
    IncompatibleRdkitInventoryError,
    LEGACY_DESCRIPTOR_IDS,
    ScientificStatus,
    ProfileStatus,
    SupportStatus,
    UnsupportedProfileError,
    build_legacy_catalog,
    discover_rdkit_inventory,
    legacy_reconciliation_document,
    load_rdkit_inventory,
    make_custom_profile,
    reconcile_legacy_descriptors,
    resolve_profile,
    validate_rdkit_inventory_runtime,
)
from hddflyzer.chem.descriptors.providers import RdkitInventoryEntry
from tests.descriptor_regression import load_reference_documents


@pytest.fixture(scope="module")
def reference_documents():
    return load_reference_documents()


@pytest.fixture(scope="module")
def rdkit_snapshot_path(tmp_path_factory, reference_documents):
    path = tmp_path_factory.mktemp("descriptor-inventory") / "rdkit_inventory.json"
    path.write_text(
        json.dumps(reference_documents["rdkit_inventory"], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def _definition(identifier, calculator=lambda molecule: 1.0, aliases=()):
    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider="test_provider",
        calculator=calculator,
        family="test",
        definition="Test-only scalar descriptor.",
        source="tests.test_descriptor_catalog",
        unit_or_convention="test convention",
        dimensionality=Dimensionality.ONE_D_TWO_D,
        support_status=SupportStatus.SUPPORTED,
        availability=AvailabilityStatus.AVAILABLE,
        implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
        scientific_status=ScientificStatus.NOT_REVIEWED,
        aliases=aliases,
        implementation_reference=f"tests:{identifier}",
    )


def test_archival_rdkit_inventory_integrity_is_runtime_independent(
    rdkit_snapshot_path, reference_documents
):
    stored = load_rdkit_inventory(rdkit_snapshot_path)
    raw = reference_documents["rdkit_inventory"]

    assert stored.rdkit_version == "2026.03.2"
    assert stored.fingerprint == (
        "ccbbbb3cf2aefddb0fbfcf731a770eadd60a9b0e17e72e7b8c0a48bb36b0c308"
    )
    assert raw["inventory_sha256"] == stored.fingerprint
    assert stored.entry_count == len(stored.entries)
    assert stored.unique_name_count == len({entry.name for entry in stored.entries})
    assert stored.duplicate_names == ()
    assert all(entry.available for entry in stored.entries)


def test_archival_legacy_reconciliation_integrity_is_runtime_independent(
    reference_documents,
):
    stored = dict(reference_documents["legacy_reconciliation"])
    fingerprint = stored.pop("reconciliation_sha256")
    encoded = json.dumps(
        stored, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")

    assert hashlib.sha256(encoded).hexdigest() == fingerprint
    assert fingerprint == (
        "b5b8c77565b0348dbc5fc67fdc765a9c1d16d804ddd33c53479cb9d38b444223"
    )
    assert len(LEGACY_DESCRIPTOR_IDS) == 68
    assert stored["resolution_counts"] == {
        "hddflyzer_derived_pending": 6,
        "hddflyzer_index_pending": 4,
        "rdkit_external_3d_deferred": 5,
        "rdkit_registry_alias": 5,
        "rdkit_registry_exact": 44,
        "unsupported_legacy_call": 4,
    }


def test_live_inventory_and_reconciliation_are_runtime_consistent(
    rdkit_snapshot_path, reference_documents
):
    current = discover_rdkit_inventory()
    archived = load_rdkit_inventory(rdkit_snapshot_path)
    rows = reconcile_legacy_descriptors(current)

    assert current.entry_count == len(current.entries)
    assert current.unique_name_count == len({entry.name for entry in current.entries})
    assert len(rows) == len(LEGACY_DESCRIPTOR_IDS)
    assert tuple(row.legacy_id for row in rows) == LEGACY_DESCRIPTOR_IDS
    assert all(
        row.provider_version == current.rdkit_version
        for row in rows
        if row.provider == "rdkit"
    )

    if current.fingerprint == archived.fingerprint:
        stored = reference_documents["legacy_reconciliation"]
        assert legacy_reconciliation_document(current) == stored
    else:
        with pytest.raises(IncompatibleRdkitInventoryError):
            reconcile_legacy_descriptors(archived)


def test_live_reconciliation_rejects_mismatched_inventory_version():
    current = discover_rdkit_inventory()
    mismatched = replace(current, rdkit_version="different-runtime")

    with pytest.raises(IncompatibleRdkitInventoryError, match="version"):
        validate_rdkit_inventory_runtime(mismatched, current)
    with pytest.raises(IncompatibleRdkitInventoryError, match="version"):
        reconcile_legacy_descriptors(mismatched)


def test_live_reconciliation_rejects_mismatched_registry_fingerprint():
    current = discover_rdkit_inventory()
    mismatched = replace(
        current,
        entries=current.entries
        + (
            RdkitInventoryEntry(
                name="fixture_only",
                implementation="tests:fixture_only",
                available=True,
            ),
        ),
    )

    with pytest.raises(IncompatibleRdkitInventoryError, match="fingerprint"):
        validate_rdkit_inventory_runtime(mismatched, current)
    with pytest.raises(IncompatibleRdkitInventoryError, match="fingerprint"):
        reconcile_legacy_descriptors(mismatched)


def test_historical_aliases_preserve_output_identity():
    catalog = build_legacy_catalog()

    molecular_weight = catalog.get("MW")
    chi2 = catalog.get("Chi2")

    assert molecular_weight.output_name == "MW"
    assert molecular_weight.aliases == ("MolWt",)
    assert catalog.resolve("MolWt") is molecular_weight
    assert chi2.aliases == ("Chi2n",)
    assert callable(chi2.calculator)


def test_qed_has_its_real_provider_and_is_not_an_hddf_index():
    qed = build_legacy_catalog().get("QED")

    assert qed.provider == "rdkit"
    assert qed.family == "drug_likeness"
    assert qed.aliases == ("qed",)


def test_failed_topological_entries_are_preserved_as_unsupported():
    catalog = build_legacy_catalog()

    for identifier in ("EccentricConnectivityIndex", "Zagreb1", "Zagreb2", "Platt"):
        definition = catalog.get(identifier)
        assert definition.support_status is SupportStatus.UNSUPPORTED
        assert definition.availability is AvailabilityStatus.UNAVAILABLE
        assert definition.calculator is None


def test_3d_entries_are_explicitly_deferred_and_require_conformers():
    catalog = build_legacy_catalog()

    for identifier in ("PMI1", "PMI2", "PMI3", "NPR1", "NPR2"):
        definition = catalog.get(identifier)
        assert definition.dimensionality is Dimensionality.THREE_D
        assert definition.support_status is SupportStatus.DEFERRED
        assert definition.availability is AvailabilityStatus.DEFERRED
        assert definition.requirements == ("conformer_3d",)


def test_new_callable_can_be_registered_without_changing_catalog_code():
    def example_calculator(molecule):
        return 7.0

    catalog = DescriptorCatalog()
    registered = catalog.register(
        _definition("example.scalar", calculator=example_calculator)
    )

    assert catalog.get("example.scalar") is registered
    assert catalog.resolve("example.scalar").calculator is example_calculator
    assert catalog.identifiers == ("example.scalar",)


def test_duplicate_stable_identifier_is_rejected_even_for_same_callable():
    calculator = lambda molecule: 1.0
    catalog = DescriptorCatalog([_definition("duplicate", calculator=calculator)])

    with pytest.raises(DuplicateDescriptorError, match="already registered"):
        catalog.register(_definition("duplicate", calculator=calculator))


def test_catalog_audit_detects_ambiguous_alias():
    catalog = DescriptorCatalog(
        [
            _definition("first", aliases=("shared",)),
            _definition("second", aliases=("shared",)),
        ]
    )

    with pytest.raises(AmbiguousDescriptorError, match="shared"):
        catalog.resolve("shared")

    duplicate = [issue for issue in catalog.audit() if issue.kind == "duplicate_reference"]
    assert len(duplicate) == 1
    assert duplicate[0].reference == "shared"
    assert duplicate[0].descriptor_ids == ("first", "second")


def test_raw_inventory_entries_not_registered_are_counted_explicitly(
    rdkit_snapshot_path,
):
    inventory = load_rdkit_inventory(rdkit_snapshot_path)
    raw_names = {entry.name for entry in inventory.entries}
    catalog = build_legacy_catalog()
    registered_names = {
        reference
        for definition in catalog
        for reference in (definition.identifier, *definition.aliases)
        if reference in raw_names
    }

    assert len(registered_names) == 49
    assert len(raw_names - registered_names) == 168
    assert "ExactMolWt" in raw_names - registered_names
    assert "MaxEStateIndex" in raw_names - registered_names


@pytest.mark.parametrize("registry_case", ["missing", "noncallable", "duplicate"])
def test_invalid_expected_rdkit_entry_preserves_historical_identity(
    monkeypatch, registry_case
):
    entries = list(legacy_module.Descriptors.descList)
    molwt = next(function for name, function in entries if name == "MolWt")
    entries = [(name, function) for name, function in entries if name != "MolWt"]
    if registry_case == "noncallable":
        entries.append(("MolWt", None))
    elif registry_case == "duplicate":
        entries.extend((("MolWt", molwt), ("MolWt", molwt)))
    monkeypatch.setattr(legacy_module.Descriptors, "descList", entries)

    definitions = legacy_module.build_legacy_definitions()
    molecular_weight = next(item for item in definitions if item.identifier == "MW")

    assert len(definitions) == 68
    assert molecular_weight.identifier == "MW"
    assert molecular_weight.aliases == ("MolWt",)
    assert molecular_weight.calculator is None
    assert molecular_weight.availability is AvailabilityStatus.UNAVAILABLE
    assert molecular_weight.support_status is SupportStatus.UNSUPPORTED
    expected_note = {
        "missing": "missing",
        "noncallable": "not callable",
        "duplicate": "duplicate",
    }[registry_case]
    assert expected_note in molecular_weight.notes

    catalog = DescriptorCatalog(definitions)
    profile = make_custom_profile(["MW"], status=ProfileStatus.EXECUTABLE)
    with pytest.raises(UnsupportedProfileError, match="not executable"):
        resolve_profile(profile, catalog, require_executable=True)
