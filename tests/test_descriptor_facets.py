# SPDX-License-Identifier: LGPL-3.0-or-later

"""Regression tests for the approved faceted descriptor characterization."""

from dataclasses import replace

import pytest

from hddflyzer.chem.descriptors import (
    BUILTIN_PROFILES,
    CHARACTERIZATION_REVISION,
    DESCRIPTOR_FACETS,
    DESCRIPTOR_GROUPS,
    DescriptorCatalog,
    DescriptorEngine,
    DIAGNOSTIC_PANEL,
    ExecutionMode,
    DescriptorRequest,
    ProfileResolutionError,
    ProfileStatus,
    build_complete_rdkit_profile,
    build_full_catalog,
    catalog_canonical_fingerprint,
    discover_rdkit_inventory,
    inspect_catalog,
    inspect_profiles,
    make_custom_profile,
    resolve_profile,
    validate_faceted_catalog,
)

from tests.descriptor_regression import load_reference_documents


def test_rev2_facets_cover_the_single_236_definition_catalog():
    catalog = build_full_catalog()

    validate_faceted_catalog(catalog)

    assert CHARACTERIZATION_REVISION == "03.2-REV2"
    assert len(catalog) == len(DESCRIPTOR_FACETS) == 236
    assert {item.identifier for item in catalog} == set(DESCRIPTOR_FACETS)
    assert all(item.facets is DESCRIPTOR_FACETS[item.identifier] for item in catalog)


def test_rev2_catalog_matches_pinned_identity_in_designated_runtime():
    reference = load_reference_documents()["full_catalog_expansion"]
    inventory = discover_rdkit_inventory()
    if inventory.rdkit_version != reference["rdkit_version"]:
        pytest.skip("Catalog identity snapshot is specific to RDKit 2026.03.2")

    # A registry change within the designated version must fail, not skip.
    assert inventory.fingerprint == reference["rdkit_inventory_sha256"]
    assert catalog_canonical_fingerprint(build_full_catalog(inventory)) == (
        reference["catalog_canonical_sha256"]
    )


@pytest.mark.parametrize("change", ["remove", "documentary_revision"])
def test_facets_do_not_change_calculation_identity_or_diagnostic_results(change):
    inventory = discover_rdkit_inventory()
    catalog = build_full_catalog(inventory)
    altered = DescriptorCatalog(
        replace(
            item,
            facets=None if change == "remove" else replace(
                item.facets, limitations=(*item.facets.limitations, "Test-only annotation")
            ),
        )
        for item in catalog
    )
    assert all(a.facets != b.facets for a, b in zip(catalog, altered, strict=True))
    assert [item.identity_payload() for item in catalog] == [
        item.identity_payload() for item in altered
    ]
    assert catalog_canonical_fingerprint(catalog) == catalog_canonical_fingerprint(altered)

    complete = build_complete_rdkit_profile(inventory)
    for profile in (*BUILTIN_PROFILES.values(), complete):
        original = resolve_profile(profile, catalog)
        revised = resolve_profile(profile, altered)
        assert original.descriptor_ids == revised.descriptor_ids
        assert original.fingerprint == revised.fingerprint
        assert original.executable == revised.executable

    original = DescriptorEngine(catalog).calculate_batch(
        DIAGNOSTIC_PANEL, complete, mode=ExecutionMode.DIAGNOSTIC
    )
    revised = DescriptorEngine(altered).calculate_batch(
        DIAGNOSTIC_PANEL, complete, mode=ExecutionMode.DIAGNOSTIC
    )
    assert original.context.canonical_sha256 == revised.context.canonical_sha256
    assert original.canonical_json() == revised.canonical_json()
    assert original.canonical_sha256 == revised.canonical_sha256


def test_provider_version_change_still_changes_catalog_and_profile_identity():
    catalog = build_full_catalog()
    modified = DescriptorCatalog(
        replace(item, provider_version="test-only-different-version")
        if item.identifier == "MW" else item
        for item in catalog
    )
    profile = make_custom_profile(["MW"], status=ProfileStatus.EXECUTABLE)
    assert catalog_canonical_fingerprint(catalog) != catalog_canonical_fingerprint(modified)
    assert resolve_profile(profile, catalog).fingerprint != resolve_profile(profile, modified).fingerprint


def test_group_members_components_and_all_57_intervals_are_exact():
    expected_edges = {
        "PEOE_VSA": (-0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0,
                     0.05, 0.1, 0.15, 0.2, 0.25, 0.3),
        "SMR_VSA": (1.29, 1.82, 2.24, 2.45, 2.75, 3.05, 3.63, 3.8, 4.0),
        "SlogP_VSA": (-0.4, -0.2, 0, 0.1, 0.15, 0.2, 0.25, 0.3,
                      0.4, 0.5, 0.6),
        "EState_VSA": (-0.39, 0.29, 0.717, 1.165, 1.54, 1.807,
                       2.05, 4.69, 9.17, 15.0),
        "VSA_EState": (4.78, 5.0, 5.41, 5.74, 6.0, 6.07, 6.45, 7.0, 11.0),
    }
    assert sum(len(DESCRIPTOR_GROUPS[name].intervals) for name in expected_edges) == 57
    for name, edges in expected_edges.items():
        intervals = DESCRIPTOR_GROUPS[name].intervals
        assert tuple(item.upper for item in intervals[:-1]) == edges
        assert intervals[0].lower is None
        assert intervals[-1].upper is None
        for index, identifier in enumerate(DESCRIPTOR_GROUPS[name].members, 1):
            facets = DESCRIPTOR_FACETS[identifier]
            assert (facets.group_id, facets.component_index) == (name, index)

    assert DESCRIPTOR_GROUPS["BCUT2D"].members == (
        "BCUT2D_MWHI", "BCUT2D_MWLOW", "BCUT2D_CHGHI", "BCUT2D_CHGLO",
        "BCUT2D_LOGPHI", "BCUT2D_LOGPLOW", "BCUT2D_MRHI", "BCUT2D_MRLOW",
    )
    assert sum(len(group.members) for group in DESCRIPTOR_GROUPS.values()) == 65


def test_partial_custom_group_requires_rationale_and_never_expands():
    catalog = build_full_catalog()
    without_rationale = make_custom_profile(
        ["PEOE_VSA1"], status=ProfileStatus.EXECUTABLE,
    )
    with pytest.raises(ProfileResolutionError, match="selection_rationale"):
        resolve_profile(without_rationale, catalog)

    explained = make_custom_profile(
        ["PEOE_VSA1"],
        status=ProfileStatus.EXECUTABLE,
        selection_rationale="A pre-registered methodological subset for this test.",
    )
    resolved = resolve_profile(explained, catalog)
    assert resolved.descriptor_ids == ("PEOE_VSA1",)


def test_complete_group_selection_preserves_order_but_candidate_is_ineligible():
    catalog = build_full_catalog()
    members = DESCRIPTOR_GROUPS["PEOE_VSA"].members
    profile = make_custom_profile(members, status=ProfileStatus.EXECUTABLE)

    resolved = resolve_profile(profile, catalog)
    assert resolved.descriptor_ids == members
    assert resolved.executable is False
    with pytest.raises(Exception, match="not executable"):
        resolve_profile(profile, catalog, require_executable=True)


def test_historical_partial_profiles_warn_without_fabricating_rationale():
    resolved = resolve_profile(BUILTIN_PROFILES["rdkit_2d"], build_full_catalog())

    assert set(resolved.warnings) == {
        "legacy_partial_group:PEOE_VSA",
        "legacy_partial_group:SMR_VSA",
        "legacy_partial_group:SlogP_VSA",
    }
    assert resolved.definition.selection_rationale == ""


def test_read_only_inspection_exposes_facets_groups_and_compatibility_labels():
    catalog_document = inspect_catalog()
    profile_document = inspect_profiles()

    assert catalog_document["catalog_definition_count"] == 236
    assert catalog_document["characterization_revision"] == "03.2-REV2"
    assert len(catalog_document["descriptors"]) == 236
    assert set(catalog_document["groups"]) == set(DESCRIPTOR_GROUPS)
    assert profile_document["compatibility_labels"] == [
        "rdkit_2d", "physicochemical", "topological", "3d", "hddf", "custom",
    ]
    complete = next(
        item for item in profile_document["configurations"]
        if item["identifier"] == "rdkit_2d_complete_registry"
    )
    assert complete["member_count"] == 217
    assert complete["status"] == "proposed"
    assert complete["strict_execution_eligible"] is False


@pytest.mark.parametrize("status", list(ProfileStatus))
@pytest.mark.parametrize("rationale", ["", "  "])
def test_r16_partial_custom_requires_rationale_in_every_status(status, rationale):
    profile = make_custom_profile(["PEOE_VSA1"], status=status, selection_rationale=rationale)
    with pytest.raises(ProfileResolutionError, match="selection_rationale"):
        resolve_profile(profile, build_full_catalog())


def test_r16_partial_proposal_diagnostic_with_rationale_preserves_selection():
    catalog = build_full_catalog()
    profile = make_custom_profile(
        ["PEOE_VSA1"], selection_rationale="Explicit diagnostic subset."
    )
    batch = DescriptorEngine(catalog).calculate_batch(
        DIAGNOSTIC_PANEL[:1], profile, mode=ExecutionMode.DIAGNOSTIC
    )
    assert batch.descriptor_ids == ("PEOE_VSA1",)
    assert batch.cell_count == 1
    assert resolve_profile(profile, catalog).warnings == ()


def test_r16_custom_identifier_does_not_inherit_historical_warning():
    profile = make_custom_profile(
        ["PEOE_VSA1"], identifier="rdkit_2d", selection_rationale="New selection."
    )
    assert resolve_profile(profile, build_full_catalog()).warnings == ()


@pytest.mark.parametrize("change", ["absent", "wrong_group", "wrong_component", "wrong_units"])
@pytest.mark.parametrize("require_complete", [True, False])
def test_r16_validator_checks_received_facets(change, require_complete):
    catalog = build_full_catalog()
    definition = catalog.resolve("PEOE_VSA1")
    facets = definition.facets
    wrong = {
        "absent": None,
        "wrong_group": replace(facets, group_id="BCUT2D"),
        "wrong_component": replace(facets, component_index=2),
        "wrong_units": replace(facets, unit_or_convention="test-only wrong units"),
    }[change]
    received = [replace(item, facets=wrong) if item.identifier == definition.identifier else item
                for item in catalog]
    with pytest.raises(ValueError, match="Facet annotation mismatch.*PEOE_VSA1"):
        validate_faceted_catalog(received, require_complete=require_complete)


def test_r16_unreviewed_extension_must_remain_unannotated():
    catalog = build_full_catalog()
    extension = replace(catalog.resolve("MW"), identifier="test_new", output_name="test_new", facets=None)
    validate_faceted_catalog([*catalog, extension], require_complete=False)
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_faceted_catalog([*catalog, extension])
    with pytest.raises(ValueError, match="Facet annotation mismatch.*test_new"):
        validate_faceted_catalog([*catalog, replace(extension, facets=DESCRIPTOR_FACETS["MW"])],
                                 require_complete=False)


@pytest.mark.parametrize("mapping,key", [(DESCRIPTOR_FACETS, "MW"), (DESCRIPTOR_GROUPS, "BCUT2D")])
def test_r16_reviewed_mappings_are_read_only(mapping, key):
    with pytest.raises(TypeError):
        mapping[key] = mapping[key]


def test_r16_diagnostic_selectable_is_not_calculation_eligibility():
    from hddflyzer.chem.descriptors import DescriptorResultStatus

    document = inspect_profiles()
    assert "does not imply" in document["diagnostic_selectable_definition"]
    records = {item["identifier"]: item for item in document["configurations"]}
    assert records["3d"]["diagnostic_selectable"] is True
    assert records["3d"]["strict_execution_eligible"] is False
    assert records["custom"]["diagnostic_selectable"] is False
    batch = DescriptorEngine(build_full_catalog()).calculate_batch(
        DIAGNOSTIC_PANEL[:1], BUILTIN_PROFILES["3d"], mode=ExecutionMode.DIAGNOSTIC
    )
    assert all(cell.status is DescriptorResultStatus.NOT_APPLICABLE
               for cell in batch.molecules[0].descriptors)


def test_r18_inspection_qualifies_archived_implementation_locators():
    document = inspect_catalog()
    historical = {
        "EccentricConnectivityIndex", "Zagreb1", "Zagreb2", "Platt",
        "HDonor_Acceptor_Ratio", "MolDensity_Index", "MolLogP_MW_Ratio",
        "PolarAtom_Fraction", "PolarSurfaceArea_Fraction", "RotatableBonds_Fraction",
        "Desirability_Profile", "LeadLikeness_Score", "Pharma_Complexity",
        "Synthetic_Accessibility",
    }
    assert {
        item["identifier"] for item in document["descriptors"]
        if item["historical_implementation_reference"]
    } == historical
    assert all(
        item["availability"] == "unavailable" and item["implementation_reference"]
        for item in document["descriptors"] if item["historical_implementation_reference"]
    )
    assert document["catalog_canonical_sha256"] == catalog_canonical_fingerprint(build_full_catalog())
