# SPDX-License-Identifier: LGPL-3.0-or-later

"""Representation-profile definition and resolution tests."""

from dataclasses import replace

import pytest

from hddflyzer.chem.descriptors import (
    AmbiguousDescriptorError,
    AvailabilityStatus,
    BUILTIN_PROFILES,
    DescriptorCatalog,
    DescriptorDefinition,
    DescriptorRequest,
    Dimensionality,
    DuplicateProfileDescriptorError,
    ImplementationStatus,
    OutputNameCollisionError,
    ProfileDefinition,
    ProfileResolutionError,
    ProfileStatus,
    ProfileType,
    ScientificStatus,
    SupportStatus,
    UnknownDescriptorError,
    UnsupportedProfileError,
    build_legacy_catalog,
    discover_rdkit_inventory,
    make_custom_profile,
    resolve_profile,
)


def _example_definition(identifier, aliases=()):
    def calculator(molecule):
        return 1.0

    return DescriptorDefinition(
        identifier=identifier,
        output_name=identifier,
        provider="example_provider",
        calculator=calculator,
        family="example_family",
        definition="Example scalar.",
        source="test",
        unit_or_convention="example convention",
        dimensionality=Dimensionality.ONE_D_TWO_D,
        support_status=SupportStatus.SUPPORTED,
        availability=AvailabilityStatus.AVAILABLE,
        implementation_status=ImplementationStatus.STRUCTURALLY_VERIFIED,
        scientific_status=ScientificStatus.NOT_REVIEWED,
        aliases=aliases,
        implementation_reference=f"tests:{identifier}",
    )


def test_exactly_six_approved_profile_types_are_present():
    assert set(ProfileType) == {
        ProfileType.RDKIT_2D,
        ProfileType.PHYSICOCHEMICAL,
        ProfileType.TOPOLOGICAL,
        ProfileType.THREE_D,
        ProfileType.HDDF,
        ProfileType.CUSTOM,
    }
    assert set(BUILTIN_PROFILES) == {item.value for item in ProfileType}
    assert BUILTIN_PROFILES["3d"].status is ProfileStatus.DEFERRED
    assert BUILTIN_PROFILES["hddf"].status is ProfileStatus.PENDING


def test_priority_profile_proposals_are_explicit_ordered_and_unique():
    expected_sizes = {"rdkit_2d": 48, "physicochemical": 24, "topological": 21}
    for profile_id, expected_size in expected_sizes.items():
        profile = BUILTIN_PROFILES[profile_id]
        references = tuple(member.reference for member in profile.members)

        assert profile.status is ProfileStatus.PROPOSED
        assert len(references) == expected_size
        assert len(set(references)) == expected_size
        assert all(member.rationale for member in profile.members)


def test_raw_rdkit_inventory_is_not_implicitly_an_approved_profile():
    inventory = discover_rdkit_inventory()
    rdkit_profile = BUILTIN_PROFILES["rdkit_2d"]

    assert inventory.entry_count > len(rdkit_profile.members)
    assert rdkit_profile.status is ProfileStatus.PROPOSED


def test_profile_resolution_is_deterministic_and_preserves_order():
    first = resolve_profile("physicochemical")
    second = resolve_profile("physicochemical")

    expected = tuple(
        member.reference for member in BUILTIN_PROFILES["physicochemical"].members
    )
    assert first.descriptor_ids == expected
    assert second.descriptor_ids == expected
    assert first.fingerprint == second.fingerprint


def test_profile_version_order_and_parameters_affect_fingerprint():
    definition = replace(
        _example_definition("parameterized"),
        parameter_names=("mode",),
    )
    other = _example_definition("other")
    catalog = DescriptorCatalog([definition, other])
    first = ProfileDefinition(
        identifier="configured",
        profile_type=ProfileType.CUSTOM,
        version="1",
        status=ProfileStatus.PROPOSED,
        members=(
            DescriptorRequest.create("parameterized", {"mode": "a"}),
            DescriptorRequest.create("other"),
        ),
        description="test",
    )

    version_changed = replace(first, version="2")
    order_changed = replace(first, members=tuple(reversed(first.members)))
    parameter_changed = replace(
        first,
        members=(
            DescriptorRequest.create("parameterized", {"mode": "b"}),
            DescriptorRequest.create("other"),
        ),
    )

    fingerprints = {
        resolve_profile(item, catalog).fingerprint
        for item in (first, version_changed, order_changed, parameter_changed)
    }
    assert len(fingerprints) == 4


def test_equivalent_parameter_order_has_same_fingerprint():
    definition = replace(
        _example_definition("parameterized"),
        parameter_names=("alpha", "beta"),
    )
    catalog = DescriptorCatalog([definition])
    first = make_custom_profile(
        [DescriptorRequest("parameterized", (("alpha", 1), ("beta", 2)))]
    )
    second = make_custom_profile(
        [DescriptorRequest("parameterized", (("beta", 2), ("alpha", 1)))]
    )

    assert resolve_profile(first, catalog).fingerprint == resolve_profile(
        second, catalog
    ).fingerprint


def test_declared_implementation_identity_affects_fingerprint():
    first_definition = _example_definition("example")
    second_definition = replace(
        first_definition,
        implementation_reference="tests:example:v2",
        definition_version="2",
    )
    profile = make_custom_profile(["example"])

    first = resolve_profile(profile, DescriptorCatalog([first_definition]))
    second = resolve_profile(profile, DescriptorCatalog([second_definition]))

    assert first.fingerprint != second.fingerprint


def test_custom_profile_rejects_unknown_and_ambiguous_references():
    catalog = DescriptorCatalog(
        [
            _example_definition("first", aliases=("shared",)),
            _example_definition("second", aliases=("shared",)),
        ]
    )

    with pytest.raises(UnknownDescriptorError, match="missing"):
        resolve_profile(make_custom_profile(["missing"]), catalog)
    with pytest.raises(AmbiguousDescriptorError, match="shared"):
        resolve_profile(make_custom_profile(["shared"]), catalog)


def test_explicit_empty_catalog_is_not_replaced_by_default_catalog():
    with pytest.raises(UnknownDescriptorError, match="MW"):
        resolve_profile(make_custom_profile(["MW"]), DescriptorCatalog())


def test_custom_profile_rejects_duplicate_identity_through_alias():
    catalog = build_legacy_catalog()
    profile = make_custom_profile(["MW", "MolWt"])

    with pytest.raises(DuplicateProfileDescriptorError, match="more than once"):
        resolve_profile(profile, catalog)


def test_executable_custom_configuration_accepts_registered_callable():
    catalog = DescriptorCatalog([_example_definition("example")])
    profile = make_custom_profile(
        ["example"],
        identifier="custom-executable",
        version="1",
        status=ProfileStatus.EXECUTABLE,
    )

    resolved = resolve_profile(profile, catalog, require_executable=True)

    assert resolved.executable is True
    assert resolved.descriptor_ids == ("example",)
    assert resolved.descriptors[0].definition.scientific_status is ScientificStatus.NOT_REVIEWED


def test_empty_custom_template_is_inspectable_but_empty_executable_is_rejected():
    template = resolve_profile("custom")

    assert template.descriptor_ids == ()
    assert template.executable is False

    empty_executable = make_custom_profile([], status=ProfileStatus.EXECUTABLE)
    with pytest.raises(UnsupportedProfileError, match="no members"):
        resolve_profile(empty_executable, DescriptorCatalog())


def test_distinct_ids_with_same_output_name_are_rejected():
    catalog = DescriptorCatalog(
        [
            replace(_example_definition("first"), output_name="same_column"),
            replace(_example_definition("second"), output_name="same_column"),
        ]
    )
    profile = make_custom_profile(["first", "second"])

    with pytest.raises(OutputNameCollisionError, match="same_column"):
        resolve_profile(profile, catalog)


def test_executable_configuration_rejects_unsupported_descriptor():
    profile = make_custom_profile(
        ["EccentricConnectivityIndex"],
        status=ProfileStatus.EXECUTABLE,
    )

    with pytest.raises(UnsupportedProfileError, match="not executable"):
        resolve_profile(profile, require_executable=True)


def test_executable_configuration_rejects_unsatisfied_requirements():
    definition = replace(
        _example_definition("needs-conformer"),
        requirements=("conformer_3d",),
    )
    profile = make_custom_profile(
        ["needs-conformer"], status=ProfileStatus.EXECUTABLE
    )

    with pytest.raises(UnsupportedProfileError, match="missing_requirements"):
        resolve_profile(
            profile,
            DescriptorCatalog([definition]),
            require_executable=True,
        )


def test_unknown_parameter_is_rejected_directly():
    profile = make_custom_profile(
        [DescriptorRequest.create("example", {"unknown": 1})]
    )

    with pytest.raises(ProfileResolutionError, match="unknown parameters"):
        resolve_profile(profile, DescriptorCatalog([_example_definition("example")]))


def test_duplicate_parameter_names_are_rejected_in_direct_constructor():
    with pytest.raises(ValueError, match="Duplicate descriptor parameter"):
        DescriptorRequest("example", (("mode", 1), ("mode", 2)))


@pytest.mark.parametrize(
    "value, match",
    [
        (float("nan"), "finite"),
        (float("inf"), "finite"),
        ({1, 2}, "unsupported non-JSON"),
        ({1: "non-string-key"}, "non-string object key"),
    ],
)
def test_nonfinite_and_unsupported_parameter_values_are_rejected(value, match):
    with pytest.raises(ValueError, match=match):
        DescriptorRequest.create("example", {"value": value})


def test_mutable_parameter_input_is_defensively_snapshotted():
    mutable = {"values": [1, 2], "options": {"enabled": True}}
    definition = replace(
        _example_definition("configured"), parameter_names=("config",)
    )
    profile = make_custom_profile(
        [DescriptorRequest.create("configured", {"config": mutable})]
    )
    catalog = DescriptorCatalog([definition])
    before = resolve_profile(profile, catalog)

    mutable["values"].append(3)
    mutable["options"]["enabled"] = False
    after = resolve_profile(profile, catalog)

    assert before.fingerprint == after.fingerprint
    assert before.descriptors[0].parameters == after.descriptors[0].parameters


def test_mutable_profile_member_input_is_defensively_snapshotted():
    members = [DescriptorRequest.create("example")]
    profile = ProfileDefinition(
        identifier="snapshot",
        profile_type=ProfileType.CUSTOM,
        version="1",
        status=ProfileStatus.PROPOSED,
        members=members,
        description="Member snapshot test.",
    )
    members.append(DescriptorRequest.create("missing"))

    resolved = resolve_profile(
        profile, DescriptorCatalog([_example_definition("example")])
    )

    assert resolved.descriptor_ids == ("example",)


def test_pending_and_deferred_profiles_cannot_be_requested_as_executable():
    for profile_id in ("hddf", "3d"):
        structurally_resolved = resolve_profile(profile_id)
        assert structurally_resolved.executable is False

        with pytest.raises(UnsupportedProfileError, match="not executable"):
            resolve_profile(profile_id, require_executable=True)


def test_one_descriptor_can_belong_to_multiple_profiles_without_duplication():
    catalog = build_legacy_catalog()
    rdkit_profile = resolve_profile("rdkit_2d", catalog)
    physicochemical = resolve_profile("physicochemical", catalog)

    rdkit_mw = next(
        item.definition
        for item in rdkit_profile.descriptors
        if item.definition.identifier == "MW"
    )
    physicochemical_mw = next(
        item.definition
        for item in physicochemical.descriptors
        if item.definition.identifier == "MW"
    )

    assert rdkit_mw is physicochemical_mw
    assert rdkit_mw.provider == "rdkit"


@pytest.mark.parametrize("name", [
    "SMILES", "identifier", "ID", "Compound_ID", "molecule_id", "row_id",
    "raw_smiles", "Canonical_SMILES", "valid_smiles", "mol_parse_status",
    "source_file", "Source_Row", "Identifier", "smiles",
])
def test_r16_metadata_names_cannot_be_descriptor_outputs(name):
    catalog = DescriptorCatalog([replace(_example_definition("example"), output_name=name)])
    profile = make_custom_profile(["example"], status=ProfileStatus.EXECUTABLE)
    with pytest.raises(OutputNameCollisionError, match="reserved output name"):
        resolve_profile(profile, catalog)


def test_r16_ordinary_output_name_stays_eligible():
    catalog = DescriptorCatalog([_example_definition("example")])
    profile = make_custom_profile(["example"], status=ProfileStatus.EXECUTABLE)
    assert resolve_profile(profile, catalog, require_executable=True).descriptor_ids == ("example",)
