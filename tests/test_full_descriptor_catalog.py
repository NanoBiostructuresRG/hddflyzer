# SPDX-License-Identifier: LGPL-3.0-or-later

"""Increment 02 regression tests for complete RDKit catalog registration."""

import hashlib
import json
from dataclasses import replace

import pytest
from rdkit.Chem import Descriptors

from hddflyzer.chem.descriptors import (
    BUILTIN_PROFILES,
    COMPLETE_RDKIT_PROFILE_ID,
    LEGACY_DESCRIPTOR_IDS,
    AvailabilityStatus,
    DescriptorCatalog,
    FullCatalogCollisionError,
    ImplementationStatus,
    IncompatibleRdkitInventoryError,
    ProfileProvenanceError,
    ProfileStatus,
    ProfileType,
    ScientificStatus,
    SupportStatus,
    UnsupportedProfileError,
    build_complete_rdkit_profile,
    build_full_catalog,
    build_full_catalog_reconciliation,
    build_legacy_catalog,
    build_safe_rdkit_registry,
    catalog_canonical_fingerprint,
    discover_rdkit_inventory,
    full_catalog_expansion_document,
    load_rdkit_inventory,
    make_custom_profile,
    resolve_profile,
)
from tests.descriptor_regression import (
    FIXTURE_PATH,
    REFERENCE_SOURCE_SHA256,
    load_reference_documents,
)


@pytest.fixture(scope="module")
def reference_documents():
    return load_reference_documents()


@pytest.fixture(scope="module")
def rdkit_snapshot_path(tmp_path_factory, reference_documents):
    path = tmp_path_factory.mktemp("full-catalog-inventory") / "rdkit_inventory.json"
    path.write_text(
        json.dumps(reference_documents["rdkit_inventory"], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


@pytest.fixture(scope="module")
def full_reconciliation():
    return build_full_catalog_reconciliation()


def test_full_catalog_covers_each_live_unique_name_once(full_reconciliation):
    inventory = full_reconciliation.inventory
    catalog = full_reconciliation.catalog
    mappings = full_reconciliation.mappings
    live_names = tuple(entry.name for entry in inventory.entries)

    assert inventory.duplicate_names == ()
    assert tuple(mapping.registry_name for mapping in mappings) == live_names
    assert len(mappings) == inventory.unique_name_count
    assert len({mapping.catalog_id for mapping in mappings}) == len(mappings)
    assert catalog.identifiers[: len(LEGACY_DESCRIPTOR_IDS)] == LEGACY_DESCRIPTOR_IDS
    assert len(LEGACY_DESCRIPTOR_IDS) == 68

    mapped_ids = {mapping.catalog_id for mapping in mappings}
    extra_historical = [item for item in catalog if item.identifier not in mapped_ids]
    assert len(extra_historical) == 19
    assert len(catalog) == len(mapped_ids) + len(extra_historical)
    for mapping in mappings:
        assert catalog.resolve(mapping.registry_name).identifier == mapping.catalog_id


def test_historical_aliases_reuse_definitions_without_duplicates(
    full_reconciliation,
):
    expected = {
        "MolWt": "MW",
        "Chi2n": "Chi2",
        "Chi3n": "Chi3",
        "Chi4n": "Chi4",
        "qed": "QED",
    }
    mapping = {
        item.registry_name: item.catalog_id
        for item in full_reconciliation.mappings
        if item.registry_name in expected
    }

    assert mapping == expected
    assert all(
        full_reconciliation.catalog.resolve(name)
        is full_reconciliation.catalog.get(identifier)
        for name, identifier in expected.items()
    )
    assert not set(expected).intersection(full_reconciliation.catalog.identifiers)


def test_designated_snapshot_reconciles_reference_counts_independently(
    rdkit_snapshot_path, reference_documents
):
    inventory = load_rdkit_inventory(rdkit_snapshot_path)
    stored = reference_documents["full_catalog_expansion"]

    assert inventory.rdkit_version == "2026.03.2"
    assert inventory.entry_count == 217
    assert inventory.unique_name_count == 217
    assert inventory.duplicate_names == ()
    assert stored["rdkit_inventory_sha256"] == inventory.fingerprint
    assert stored["counts"] == {
        "catalog_definition_count": 236,
        "complete_profile_exclusion_count": 0,
        "complete_profile_member_count": 217,
        "extra_historical_definition_count": 19,
        "new_rdkit_definition_count": 168,
        "numerically_validated_registry_count": 0,
        "pending_metadata_definition_count": 236,
        "registry_backed_definition_count": 217,
        "registry_callable_count": 217,
        "registry_entry_count": 217,
        "registry_mapping_count": 217,
        "registry_unique_name_count": 217,
        "reused_legacy_definition_count": 49,
        "scientifically_approved_registry_count": 0,
        "technically_supported_registry_count": 49,
        "unavailable_catalog_definition_count": 14,
    }


def test_live_report_matches_snapshot_only_in_designated_runtime(
    rdkit_snapshot_path, reference_documents
):
    live = discover_rdkit_inventory()
    archived = load_rdkit_inventory(rdkit_snapshot_path)
    stored = reference_documents["full_catalog_expansion"]

    if live.fingerprint == archived.fingerprint:
        assert full_catalog_expansion_document(live) == stored
    else:
        with pytest.raises(IncompatibleRdkitInventoryError):
            full_catalog_expansion_document(archived)


def test_exact_mol_weight_and_estate_are_custom_selectable_with_live_identity(
    full_reconciliation,
):
    registry, problems = build_safe_rdkit_registry()
    catalog = full_reconciliation.catalog
    profile = make_custom_profile(
        ["ExactMolWt", "MaxEStateIndex"],
        identifier="new-rdkit-examples",
    )

    resolved = resolve_profile(profile, catalog)

    assert problems == {}
    assert resolved.descriptor_ids == ("ExactMolWt", "MaxEStateIndex")
    assert resolved.descriptors[0].definition.calculator is registry["ExactMolWt"]
    assert resolved.descriptors[1].definition.calculator is registry["MaxEStateIndex"]
    assert resolved.executable is False


def test_complete_registry_profile_is_separate_proposed_and_collision_free(
    full_reconciliation,
):
    profile = build_complete_rdkit_profile(full_reconciliation.inventory)
    resolved = resolve_profile(profile, full_reconciliation.catalog)

    assert profile.identifier == COMPLETE_RDKIT_PROFILE_ID
    assert profile.profile_type is ProfileType.RDKIT_2D
    assert profile.status is ProfileStatus.PROPOSED
    assert profile.provenance is not None
    assert profile.provenance.provider_version == full_reconciliation.inventory.rdkit_version
    assert profile.provenance.registry_inventory_sha256 == (
        full_reconciliation.inventory.fingerprint
    )
    assert profile.provenance.catalog_canonical_sha256 == (
        catalog_canonical_fingerprint(full_reconciliation.catalog)
    )
    assert profile.identifier not in BUILTIN_PROFILES
    assert len(profile.members) == len(full_reconciliation.mappings)
    assert len(set(resolved.descriptor_ids)) == len(resolved.descriptor_ids)
    assert len({item.definition.output_name for item in resolved.descriptors}) == len(
        resolved.descriptors
    )
    assert resolved.executable is False
    with pytest.raises(UnsupportedProfileError, match="not executable"):
        resolve_profile(
            profile,
            full_reconciliation.catalog,
            require_executable=True,
        )


def test_complete_registry_profile_rejects_foreign_provider_version(
    full_reconciliation,
):
    profile = build_complete_rdkit_profile(full_reconciliation.inventory)
    foreign = DescriptorCatalog(
        replace(definition, provider_version="foreign-version")
        if definition.provider == "rdkit"
        else definition
        for definition in full_reconciliation.catalog
    )

    with pytest.raises(ProfileProvenanceError, match="provider version"):
        resolve_profile(profile, foreign)


def test_complete_registry_profile_rejects_same_version_membership_drift(
    monkeypatch,
    full_reconciliation,
):
    original_profile = build_complete_rdkit_profile(full_reconciliation.inventory)
    original_resolved = resolve_profile(
        original_profile, full_reconciliation.catalog
    )
    entries = list(Descriptors.descList)
    monkeypatch.setattr(
        Descriptors,
        "descList",
        entries + [("AuditFixtureNew", lambda molecule: 0.0)],
    )
    changed = build_full_catalog_reconciliation()

    with pytest.raises(ProfileProvenanceError, match="catalog provenance mismatch"):
        resolve_profile(original_profile, changed.catalog)

    rebuilt_profile = build_complete_rdkit_profile(changed.inventory)
    rebuilt_resolved = resolve_profile(rebuilt_profile, changed.catalog)

    assert len(rebuilt_profile.members) == len(original_profile.members) + 1
    assert rebuilt_profile.provenance is not None
    assert original_profile.provenance is not None
    assert rebuilt_profile.provenance.registry_inventory_sha256 != (
        original_profile.provenance.registry_inventory_sha256
    )
    assert rebuilt_profile.provenance.catalog_canonical_sha256 != (
        original_profile.provenance.catalog_canonical_sha256
    )
    assert rebuilt_resolved.fingerprint != original_resolved.fingerprint


def test_complete_registry_profile_same_origin_fingerprint_is_deterministic(
    full_reconciliation,
):
    first = build_complete_rdkit_profile(full_reconciliation.inventory)
    second = build_complete_rdkit_profile(full_reconciliation.inventory)

    assert first.provenance == second.provenance
    assert resolve_profile(first, full_reconciliation.catalog).fingerprint == (
        resolve_profile(second, full_reconciliation.catalog).fingerprint
    )


def test_existing_profile_configurations_and_default_catalog_are_unchanged():
    expected = {
        "rdkit_2d": ("0.1-proposal", 48),
        "physicochemical": ("0.1-proposal", 24),
        "topological": ("0.1-proposal", 21),
        "3d": ("0.1-deferred", 5),
        "hddf": ("0.1-pending", 4),
        "custom": ("0.1-template", 0),
    }

    assert set(ProfileType) == {
        ProfileType.RDKIT_2D,
        ProfileType.PHYSICOCHEMICAL,
        ProfileType.TOPOLOGICAL,
        ProfileType.THREE_D,
        ProfileType.HDDF,
        ProfileType.CUSTOM,
    }
    assert {
        key: (value.version, len(value.members))
        for key, value in BUILTIN_PROFILES.items()
    } == expected
    assert len(build_legacy_catalog()) == 68
    assert resolve_profile("rdkit_2d").descriptor_ids == tuple(
        member.reference for member in BUILTIN_PROFILES["rdkit_2d"].members
    )


def test_new_metadata_is_pending_without_validation_or_approval(
    full_reconciliation,
):
    additions = [
        mapping.definition
        for mapping in full_reconciliation.mappings
        if not mapping.reused_legacy_definition
    ]

    assert len(additions) == full_reconciliation.new_definition_count
    assert all(item.availability is AvailabilityStatus.AVAILABLE for item in additions)
    assert all(item.support_status is SupportStatus.CANDIDATE for item in additions)
    assert all(
        item.implementation_status is ImplementationStatus.STRUCTURALLY_VERIFIED
        for item in additions
    )
    assert all(item.scientific_status is ScientificStatus.NOT_REVIEWED for item in additions)
    assert all("coordinate_requirements" in item.metadata_pending for item in additions)
    assert all("parameter_contract" in item.metadata_pending for item in additions)
    assert all(not item.parameter_names for item in additions)
    assert not any(
        item.implementation_status is ImplementationStatus.VALIDATED
        for item in full_reconciliation.catalog
    )
    assert not any(
        item.scientific_status is ScientificStatus.APPROVED
        for item in full_reconciliation.catalog
    )


def test_known_provider_defaults_are_evidenced_but_not_exposed_as_kwargs(
    full_reconciliation,
):
    mappings = {
        mapping.registry_name: mapping for mapping in full_reconciliation.mappings
    }

    assert dict(mappings["MaxEStateIndex"].parameter_evidence.known_defaults) == {
        "force": 1
    }
    assert dict(mappings["SPS"].parameter_evidence.known_defaults) == {
        "normalize": True
    }
    assert mappings["ExactMolWt"].parameter_evidence.variadic_parameters == (
        "x",
        "y",
    )
    assert mappings["ExactMolWt"].definition.parameter_names == ()


def test_full_build_order_report_and_fingerprints_are_deterministic(
    full_reconciliation,
):
    repeated = build_full_catalog_reconciliation(full_reconciliation.inventory)

    assert repeated.catalog.identifiers == full_reconciliation.catalog.identifiers
    assert [item.to_dict() for item in repeated.mappings] == [
        item.to_dict() for item in full_reconciliation.mappings
    ]
    assert catalog_canonical_fingerprint(repeated.catalog) == (
        catalog_canonical_fingerprint(full_reconciliation.catalog)
    )
    assert full_catalog_expansion_document(repeated.inventory) == (
        full_catalog_expansion_document(full_reconciliation.inventory)
    )


def test_catalog_fingerprint_recognizes_metadata_change(full_reconciliation):
    definitions = list(full_reconciliation.catalog)
    index = next(
        index
        for index, definition in enumerate(definitions)
        if definition.identifier == "ExactMolWt"
    )
    definitions[index] = replace(definitions[index], family="changed_fixture")
    changed = DescriptorCatalog(definitions)

    assert catalog_canonical_fingerprint(changed) != catalog_canonical_fingerprint(
        full_reconciliation.catalog
    )


def test_expansion_canonical_hash_is_not_the_archived_file_byte_hash(
    reference_documents,
):
    raw = dict(reference_documents["full_catalog_expansion"])
    expected = raw.pop("canonical_content_sha256")
    canonical_bytes = json.dumps(
        raw,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    archived_byte_hash = REFERENCE_SOURCE_SHA256["full_catalog_expansion"]

    assert hashlib.sha256(canonical_bytes).hexdigest() == expected
    assert archived_byte_hash == (
        "e5b6942f33c6b466e05cff745402e935ae79de313922bb0a1f78267275bea413"
    )
    assert archived_byte_hash != expected


def test_full_builder_rejects_duplicate_registry_names(monkeypatch):
    entries = list(Descriptors.descList)
    name, function = entries[0]
    monkeypatch.setattr(Descriptors, "descList", entries + [(name, function)])

    with pytest.raises(FullCatalogCollisionError, match="duplicate names"):
        build_full_catalog()


def test_full_builder_keeps_noncallable_new_name_explicitly_unavailable(monkeypatch):
    entries = [
        (name, None if name == "ExactMolWt" else function)
        for name, function in Descriptors.descList
    ]
    monkeypatch.setattr(Descriptors, "descList", entries)

    definition = build_full_catalog().get("ExactMolWt")

    assert definition.calculator is None
    assert definition.availability is AvailabilityStatus.UNAVAILABLE
    assert definition.support_status is SupportStatus.UNSUPPORTED
    assert definition.implementation_status is ImplementationStatus.NOT_VALIDATED


def test_unavailable_historical_binding_does_not_claim_callable_identity(monkeypatch):
    entries = [
        (name, None if name == "MolWt" else function)
        for name, function in Descriptors.descList
    ]
    monkeypatch.setattr(Descriptors, "descList", entries)

    reconciliation = build_full_catalog_reconciliation()
    mapping = next(
        item for item in reconciliation.mappings if item.registry_name == "MolWt"
    )
    report = full_catalog_expansion_document(reconciliation.inventory)
    row = next(item for item in report["entries"] if item["registry_name"] == "MolWt")

    assert mapping.catalog_id == "MW"
    assert mapping.definition.identifier == "MW"
    assert mapping.definition.availability is AvailabilityStatus.UNAVAILABLE
    assert "same object" not in mapping.family_rationale
    assert "No positive callable-identity verification" in mapping.family_rationale
    assert "not callable" in mapping.family_rationale
    assert row["availability"] == "unavailable"
    assert row["family_rationale"] == mapping.family_rationale


def test_expansion_reference_is_available_in_test_fixture(reference_documents):
    assert FIXTURE_PATH.is_file()
    stored = reference_documents["full_catalog_expansion"]
    assert stored["artifact_id"] == "rdkit_full_catalog_expansion"


def test_full_builder_rejects_new_name_collision_with_legacy_identity(monkeypatch):
    entries = list(Descriptors.descList)
    monkeypatch.setattr(
        Descriptors,
        "descList",
        entries + [("Platt", lambda molecule: 1.0)],
    )

    with pytest.raises(FullCatalogCollisionError, match="collides with legacy ID"):
        build_full_catalog()
