# SPDX-License-Identifier: LGPL-3.0-or-later

"""Integration and regression evidence for the Increment 03 diagnostic panel."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
import platform

import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from hddflyzer.chem.descriptors import (
    DescriptorCatalog,
    DescriptorEngine,
    DescriptorResultStatus,
    DIAGNOSTIC_PANEL,
    ExecutionMode,
    ProfileProvenanceError,
    ProfileStatus,
    build_complete_rdkit_profile,
    build_full_catalog_reconciliation,
    build_increment03_diagnostic_report,
    make_custom_profile,
)
from hddflyzer.chem.descriptors.diagnostics import diagnostic_report_json
from hddflyzer.version import __version__ as hddflyzer_version
from tests.descriptor_regression import (canonical_json_sha256, load_reference_documents)


@pytest.fixture(scope="module")
def reference_documents():
    return load_reference_documents()


@pytest.fixture(scope="module")
def reconciliation():
    return build_full_catalog_reconciliation()


@pytest.fixture(scope="module")
def panel_result(reconciliation):
    profile = build_complete_rdkit_profile(reconciliation.inventory)
    return DescriptorEngine(reconciliation.catalog).calculate_batch(
        DIAGNOSTIC_PANEL, profile, mode=ExecutionMode.DIAGNOSTIC
    )


def _cell(molecule, descriptor_id):
    return next(
        item for item in molecule.descriptors if item.descriptor_id == descriptor_id
    )


def test_complete_panel_has_exact_ordered_8_by_live_registry_schema(
    reconciliation, panel_result
):
    assert len(panel_result.molecules) == 8
    assert len(panel_result.descriptor_ids) == reconciliation.inventory.unique_name_count
    assert panel_result.cell_count == 8 * reconciliation.inventory.unique_name_count
    assert [item.identifier for item in panel_result.molecules] == [
        item.identifier for item in DIAGNOSTIC_PANEL
    ]
    assert all(
        tuple(cell.descriptor_id for cell in molecule.descriptors)
        == panel_result.descriptor_ids
        for molecule in panel_result.molecules
    )


def test_designated_runtime_actual_coverage_and_outcomes(panel_result):
    if rdBase.rdkitVersion != "2026.03.2":
        pytest.skip("Snapshot-specific numerical coverage is recorded for RDKit 2026.03.2")

    assert len(panel_result.descriptor_ids) == 217
    assert panel_result.cell_count == 1736
    assert panel_result.status_counts == {
        "calculated": 1511,
        "not_applicable": 0,
        "unavailable": 0,
        "calculation_error": 0,
        "non_finite": 8,
        "invalid_molecule": 217,
    }
    assert panel_result.calculated_zero_count == 1033
    sodium = next(
        item for item in panel_result.molecules if item.identifier == "sodium_acetate"
    )
    non_finite = {
        item.descriptor_id
        for item in sodium.descriptors
        if item.status is DescriptorResultStatus.NON_FINITE
    }
    assert non_finite == {
        "BCUT2D_MWHI",
        "BCUT2D_MWLOW",
        "BCUT2D_CHGHI",
        "BCUT2D_CHGLO",
        "BCUT2D_LOGPHI",
        "BCUT2D_LOGPLOW",
        "BCUT2D_MRHI",
        "BCUT2D_MRLOW",
    }


def test_invalid_case_is_217_explicit_invalid_cells(panel_result):
    invalid = panel_result.molecules[-1]

    assert invalid.identifier == "invalid_smiles"
    assert invalid.valid is False
    assert invalid.raw_smiles == "C1CC"
    assert invalid.status_counts["invalid_molecule"] == len(panel_result.descriptor_ids)
    assert all(cell.value is None for cell in invalid.descriptors)


def test_reference_values_and_observed_zeros_are_not_missing(panel_result):
    ethanol, benzene = panel_result.molecules[:2]
    ethanol_ring = _cell(ethanol, "RingCount")
    ethanol_mw = _cell(ethanol, "MW")
    benzene_aromatic = _cell(benzene, "NumAromaticRings")

    assert ethanol_ring.status is DescriptorResultStatus.CALCULATED
    assert ethanol_ring.value == 0
    assert ethanol_mw.value == pytest.approx(46.069)
    assert benzene_aromatic.value == 1


def test_historical_and_new_rdkit_defaults_are_recorded_as_evidence(panel_result):
    contexts = {
        item.descriptor_id: item for item in panel_result.context.descriptors
    }
    ipc = contexts["Ipc"].to_dict()
    sps = contexts["SPS"].to_dict()

    assert ipc["parameter_overrides"] == {}
    assert ipc["provider_parameter_evidence"]["known_defaults"] == {
        "avg": False,
        "dMat": None,
        "forceDMat": False,
    }
    assert sps["parameter_overrides"] == {}
    assert sps["provider_parameter_evidence"]["known_defaults"] == {
        "normalize": True
    }
    assert ipc["provider_parameter_evidence"]["defaults_injected"] is False
    assert sps["provider_parameter_evidence"]["defaults_injected"] is False


def test_charges_fragments_and_stereochemistry_are_preserved(panel_result):
    stereo_a = panel_result.molecules[3]
    stereo_b = panel_result.molecules[4]
    cation = panel_result.molecules[5]
    salt = panel_result.molecules[6]

    assert stereo_a.canonical_isomeric_smiles == "C[C@H](O)C(=O)O"
    assert stereo_b.canonical_isomeric_smiles == "C[C@@H](O)C(=O)O"
    assert stereo_a.canonical_isomeric_smiles != stereo_b.canonical_isomeric_smiles
    assert cation.formal_charge == 1
    assert cation.fragment_count == 1
    assert salt.formal_charge == 0
    assert salt.fragment_count == 2
    assert salt.canonical_isomeric_smiles == "CC(=O)[O-].[Na+]"


@pytest.mark.parametrize(
    ("case_index", "descriptor_id", "registry_name"),
    [
        (0, "MW", "MolWt"),
        (0, "RingCount", "RingCount"),
        (1, "NumAromaticRings", "NumAromaticRings"),
        (5, "TPSA", "TPSA"),
    ],
)
def test_selected_engine_values_equal_direct_rdkit_on_same_parse(
    panel_result, case_index, descriptor_id, registry_name
):
    registry = dict(Descriptors.descList)
    molecule_result = panel_result.molecules[case_index]
    molecule = Chem.MolFromSmiles(molecule_result.raw_smiles)
    expected = registry[registry_name](molecule)

    assert _cell(molecule_result, descriptor_id).value == pytest.approx(expected)


def test_equivalent_smiles_agree_for_appropriate_scalar_descriptors(reconciliation):
    profile = make_custom_profile(
        ["MolWt", "RingCount", "NumHAcceptors"],
        identifier="equivalent-smiles-diagnostic",
        status=ProfileStatus.PROPOSED,
    )
    batch = DescriptorEngine(reconciliation.catalog).calculate_batch(
        (
            DIAGNOSTIC_PANEL[0],
            type(DIAGNOSTIC_PANEL[0])("ethanol_reordered", "OCC"),
        ),
        profile,
        mode="diagnostic",
    )

    assert [cell.value for cell in batch.molecules[0].descriptors] == [
        cell.value for cell in batch.molecules[1].descriptors
    ]
    assert batch.molecules[0].canonical_isomeric_smiles == (
        batch.molecules[1].canonical_isomeric_smiles
    )


def test_nineteen_historical_nonregistry_descriptors_are_not_invoked(reconciliation):
    mapped_ids = {item.catalog_id for item in reconciliation.mappings}
    extra_ids = tuple(
        item.identifier for item in reconciliation.catalog if item.identifier not in mapped_ids
    )
    profile = make_custom_profile(
        extra_ids,
        identifier="historical-extra",
        status=ProfileStatus.PROPOSED,
    )
    result = DescriptorEngine(reconciliation.catalog).calculate_molecule(
        "ethanol", "CCO", profile, mode="diagnostic"
    )

    assert len(extra_ids) == 19
    assert result.status_counts == {
        "calculated": 0,
        "not_applicable": 5,
        "unavailable": 14,
        "calculation_error": 0,
        "non_finite": 0,
        "invalid_molecule": 0,
    }
    assert all(cell.value is None for cell in result.descriptors)


def test_engine_rejects_complete_profile_catalog_provenance_mismatch(reconciliation):
    profile = build_complete_rdkit_profile(reconciliation.inventory)
    definitions = list(reconciliation.catalog)
    definitions[0] = replace(definitions[0], notes="provenance drift fixture")
    foreign = DescriptorCatalog(definitions)

    with pytest.raises(ProfileProvenanceError, match="provenance mismatch"):
        DescriptorEngine(foreign).calculate_batch(
            DIAGNOSTIC_PANEL[:1], profile, mode="diagnostic"
        )


def test_report_builder_is_deterministic_strict_json_and_records_dirty_source(
    reconciliation,
):
    paths = ("tests/test_descriptor_engine.py", "hddflyzer/chem/descriptors/engine.py")
    first = build_increment03_diagnostic_report(
        reconciliation=reconciliation,
        source_commit="a31943f-fixture",
        working_tree_modified_paths=reversed(paths),
    )
    second = build_increment03_diagnostic_report(
        reconciliation=reconciliation,
        source_commit="a31943f-fixture",
        working_tree_modified_paths=paths,
    )

    assert first == second
    assert first["source_control"] == {
        "source_commit": "a31943f-fixture",
        "working_tree_clean": False,
        "working_tree_modified_paths": sorted(paths),
    }
    assert len(first["descriptor_coverage"]) == reconciliation.inventory.unique_name_count
    assert first["historical_nonregistry_nonexecution"]["descriptor_count"] == 19
    serialized = diagnostic_report_json(first)
    assert ": NaN" not in serialized
    assert ": Infinity" not in serialized
    assert json.loads(serialized) == first


# These five cells differed in CI job 142341232830 (58a022f), despite
# identical RDKit version. All other cell values must still match exactly.
# This narrow numerical comparison is not a change to scientific validation.
_BCUT_CROSS_RUNTIME_CELLS = frozenset({
    ("benzene", "BCUT2D_CHGHI"),
    ("benzene", "BCUT2D_CHGLO"),
    ("benzene", "BCUT2D_MRHI"),
    ("cyclohexane", "BCUT2D_MWHI"),
    ("cyclohexane", "BCUT2D_MWLOW"),
})
_BCUT_CROSS_RUNTIME_REL_TOL = 1e-14
_NORMALIZED_HDDFLYZER_VERSION = "<normalized-for-comparison>"


def _normalize_hddflyzer_version_fields(report):
    engine = report["engine_result"]
    engine["environment"]["hddflyzer"] = _NORMALIZED_HDDFLYZER_VERSION
    engine["execution_context"]["environment"][
        "hddflyzer"
    ] = _NORMALIZED_HDDFLYZER_VERSION


def _regression_comparison_copy(report):
    """Check unmodified report hashes before normalizing comparison-only fields."""
    copy = deepcopy(report)
    content_hash = copy.pop("canonical_content_sha256")
    assert canonical_json_sha256(copy) == content_hash
    engine = copy["engine_result"]
    assert canonical_json_sha256(engine) == copy.pop("engine_result_canonical_sha256")
    context = engine["execution_context"]
    context_hash = canonical_json_sha256(context)
    assert engine.pop("execution_context_sha256") == context_hash
    assert engine["environment"] == context["environment"]
    for molecule in engine["molecules"]:
        assert molecule.pop("execution_context_sha256") == context_hash

    _normalize_hddflyzer_version_fields(copy)

    # Permit only a Python patch-version difference. Compare its major/minor,
    # and preserve every other environment, schema and provenance field.
    python_version = context["environment"]["python"]
    python_parts = python_version.split(".")
    assert len(python_parts) == 3 and all(part.isdigit() for part in python_parts)
    python_series = ".".join(python_parts[:2])
    context["environment"]["python"] = python_series
    engine["environment"]["python"] = python_series
    return copy


def test_hddflyzer_version_normalization_preserves_other_provenance_differences():
    reference = {
        "engine_result": {
            "environment": {"hddflyzer": "0.1.5"},
            "execution_context": {
                "environment": {"hddflyzer": "0.1.5"},
                "catalog": {"canonical_sha256": "reference-catalog-hash"},
            },
        }
    }
    live = deepcopy(reference)
    live["engine_result"]["environment"]["hddflyzer"] = "0.1.6"
    live["engine_result"]["execution_context"]["environment"][
        "hddflyzer"
    ] = "0.1.6"
    live["engine_result"]["execution_context"]["catalog"][
        "canonical_sha256"
    ] = "different-catalog-hash"

    _normalize_hddflyzer_version_fields(reference)
    _normalize_hddflyzer_version_fields(live)

    assert reference["engine_result"]["environment"] == live["engine_result"][
        "environment"
    ]
    assert reference["engine_result"]["execution_context"]["environment"] == live[
        "engine_result"
    ]["execution_context"]["environment"]
    assert reference["engine_result"]["execution_context"]["catalog"] != live[
        "engine_result"
    ]["execution_context"]["catalog"]
    assert reference != live


def _compare_reference_cell_value(molecule_id, reference_cell, live_cell):
    reference_value = reference_cell["value"]
    live_value = live_cell["value"]
    key = (molecule_id, reference_cell["descriptor_id"])
    if (
        key in _BCUT_CROSS_RUNTIME_CELLS
        and reference_cell["status"] == live_cell["status"] == "calculated"
        and type(reference_value) is float and type(live_value) is float
        and reference_value != 0 and live_value != 0
    ):
        assert math.isfinite(reference_value) and math.isfinite(live_value), key
        assert math.isclose(
            reference_value, live_value,
            rel_tol=_BCUT_CROSS_RUNTIME_REL_TOL, abs_tol=0.0,
        ), (key, reference_value, live_value)
    else:
        assert type(reference_value) is type(live_value), key
        assert reference_value == live_value, (key, reference_value, live_value)


def test_cross_runtime_bcut_comparison_is_narrow():
    # Independent expected identities from the immutable historical fixture.
    expected = {
        ("benzene", "BCUT2D_CHGHI"),
        ("benzene", "BCUT2D_CHGLO"),
        ("benzene", "BCUT2D_MRHI"),
        ("cyclohexane", "BCUT2D_MWHI"),
        ("cyclohexane", "BCUT2D_MWLOW"),
    }
    assert _BCUT_CROSS_RUNTIME_CELLS == expected
    for molecule_id, descriptor_id in sorted(expected):
        reference = {"descriptor_id": descriptor_id, "status": "calculated", "value": 1.5}
        live = {**reference, "value": math.nextafter(1.5, 2.0)}
        _compare_reference_cell_value(molecule_id, reference, live)
        wrong_molecule = "cyclohexane" if molecule_id == "benzene" else "lactic_acid_stereo_A"
        with pytest.raises(AssertionError):
            _compare_reference_cell_value(wrong_molecule, reference, live)
        with pytest.raises(AssertionError):
            _compare_reference_cell_value(molecule_id, reference, {**live, "value": 1.500001})
        with pytest.raises(AssertionError):
            _compare_reference_cell_value(molecule_id, {**reference, "value": 0.0},
                                          {**live, "value": 1e-16})
        with pytest.raises(AssertionError):
            _compare_reference_cell_value(molecule_id, reference, {**live, "value": float("nan")})


def test_consolidated_diagnostic_reference_matches_live_designated_environment(
    reconciliation, reference_documents
):
    if rdBase.rdkitVersion != "2026.03.2":
        pytest.skip("Artifact is specific to the designated RDKit runtime")
    original = reference_documents["diagnostic_regression"]
    expected = build_increment03_diagnostic_report(
        reconciliation=reconciliation,
        source_commit=original["source_control"]["source_commit"],
        working_tree_modified_paths=original["source_control"][
            "working_tree_modified_paths"
        ],
    )
    assert expected["engine_result"]["environment"]["python"] == platform.python_version()
    assert expected["engine_result"]["environment"][
        "hddflyzer"
    ] == hddflyzer_version
    assert expected["engine_result"]["execution_context"]["environment"][
        "hddflyzer"
    ] == hddflyzer_version
    reference_copy = _regression_comparison_copy(original)
    live_copy = _regression_comparison_copy(expected)
    assert len(reference_copy["engine_result"]["molecules"]) == len(live_copy["engine_result"]["molecules"])

    compared_cells = 0
    finite_values = 0
    observed_zeros = 0
    status_counts = {}
    for reference_molecule, live_molecule in zip(
        reference_copy["engine_result"]["molecules"],
        live_copy["engine_result"]["molecules"],
    ):
        assert reference_molecule["identifier"] == live_molecule["identifier"]
        assert len(reference_molecule["descriptors"]) == len(live_molecule["descriptors"])
        for reference_cell, live_cell in zip(
            reference_molecule["descriptors"], live_molecule["descriptors"]
        ):
            assert (
                reference_cell["descriptor_id"],
                reference_cell["output_name"],
                reference_cell["status"],
            ) == (
                live_cell["descriptor_id"],
                live_cell["output_name"],
                live_cell["status"],
            )
            _compare_reference_cell_value(reference_molecule["identifier"], reference_cell, live_cell)
            compared_cells += 1
            status = live_cell["status"]
            status_counts[status] = status_counts.get(status, 0) + 1
            if status == "calculated":
                finite_values += 1
                observed_zeros += live_cell["value"] == 0
            # Only normalize the comparison copy, after a successful check.
            live_cell["value"] = reference_cell["value"]

    assert reference_copy == live_copy

    assert compared_cells == 1736
    assert finite_values == 1511
    assert observed_zeros == 1033
    assert status_counts == {
        "calculated": 1511,
        "non_finite": 8,
        "invalid_molecule": 217,
    }

    stored = dict(original)
    canonical_hash = stored.pop("canonical_content_sha256")
    canonical = json.dumps(
        stored,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    assert hashlib.sha256(canonical).hexdigest() == canonical_hash
    assert stored["engine_result"]["summary"] == {
        "molecule_count": 8,
        "descriptor_count": 217,
        "cell_count": 1736,
        "status_counts": {
            "calculated": 1511,
            "not_applicable": 0,
            "unavailable": 0,
            "calculation_error": 0,
            "non_finite": 8,
            "invalid_molecule": 217,
        },
        "calculated_zero_count": 1033,
    }
    assert stored["source_control"]["source_commit"].startswith("a31943f")
    assert stored["source_control"]["working_tree_clean"] is False
    assert stored["schema_version"] == "1.2"
    assert stored["engine_result"]["schema_version"] == "1.2"
    assert stored["historical_nonregistry_nonexecution"]["descriptor_count"] == 19
    assert stored["historical_nonregistry_nonexecution"]["status_counts"] == {
        "calculated": 0,
        "calculation_error": 0,
        "invalid_molecule": 0,
        "non_finite": 0,
        "not_applicable": 5,
        "unavailable": 14,
    }
