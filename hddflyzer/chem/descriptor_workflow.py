# SPDX-License-Identifier: LGPL-3.0-or-later

"""Filesystem adapter for explicit descriptor-engine calculations.

The calculation policy remains in :mod:`hddflyzer.chem.descriptors`.  This
module only adapts registry rows to one engine batch and publishes auditable
artifacts; it contains no descriptor dispatch or alternate calculation loop.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterable
from uuid import uuid4

import pandas as pd

from hddflyzer.config import get_dataset_path, get_features_path, get_path
from hddflyzer.data.registry import ensure_registry, resolve_registry_csv
from hddflyzer.io import update_manifest
from hddflyzer.io.readers import _validate_staged_feature_files
from hddflyzer.utils.naming import validate_tag

from .descriptors import (
    BUILTIN_PROFILES,
    CHARACTERIZATION_REVISION,
    COMPLETE_RDKIT_PROFILE_ID,
    BatchResult,
    DescriptorEngine,
    DescriptorResultStatus,
    ExecutionMode,
    MoleculeInput,
    ProfileDefinition,
    ProfileStatus,
    ProfileType,
    build_complete_rdkit_profile,
    build_full_catalog,
    group_selection_evidence,
    inspect_catalog,
    inspect_profiles,
    resolve_profile,
)

from hddflyzer.chem.descriptors.profiles import _load_profile_file_with_sha256


WORKFLOW_SCHEMA_VERSION = "1.0"
RESULTS_FILENAME = "descriptor_results.json"
METADATA_FILENAME = "features_metadata.json"
FEATURES_FILENAME = "features.csv"
PICKLE_FILENAME = "features.pkl"
ATTEMPT_STATUS_FILENAME = "descriptor_attempt_status.json"


class DescriptorWorkflowError(ValueError):
    """Invalid selection, registry input or artifact publication request."""


class ArtifactPublicationError(DescriptorWorkflowError):
    """A validated calculation could not be published consistently."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(document: object) -> str:
    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _strict_json(path: str | Path, document: object) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            document,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")


def resolve_profile_selection(
    profile: str | ProfileDefinition | None = None,
    *,
    profile_file: str | Path | None = None,
) -> tuple[ProfileDefinition, str | None]:
    """Return one explicit configuration and optional source-file fingerprint."""

    if profile is not None and profile_file is not None:
        raise DescriptorWorkflowError("--profile and --profile-file are mutually exclusive")
    if profile is None and profile_file is None:
        raise DescriptorWorkflowError(
            "An explicit descriptor configuration is required; use --profile "
            "or --profile-file. No molecular representation is implicit."
        )
    if profile_file is not None:
        return _load_profile_file_with_sha256(profile_file)
    if isinstance(profile, ProfileDefinition):
        return profile, None
    if not isinstance(profile, str) or not profile.strip():
        raise DescriptorWorkflowError("profile must be a nonempty configuration ID")
    if profile == COMPLETE_RDKIT_PROFILE_ID:
        return build_complete_rdkit_profile(), None
    try:
        return BUILTIN_PROFILES[profile], None
    except KeyError as exc:
        raise DescriptorWorkflowError(
            f"Unknown profile {profile!r}. Inspect available configurations with "
            "'hddflyzer chem descriptors profiles'."
        ) from exc


def _read_registry(tag: str) -> pd.DataFrame:
    ensure_registry(tag)
    path = resolve_registry_csv(tag)
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise DescriptorWorkflowError(f"Cannot read registry {path!r}: {exc}") from exc
    required = {"identifier", "SMILES"}
    missing = required - set(frame.columns)
    if missing:
        raise DescriptorWorkflowError(
            "Registry is missing required columns: " + ", ".join(sorted(missing))
        )
    return frame


def _valid_flag(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_feature_inputs(
    tag: str,
    *,
    sampled: bool = False,
) -> tuple[tuple[MoleculeInput, ...], dict[str, object]]:
    """Audit the registry/sample identity contract and build ordered inputs."""

    registry = _read_registry(tag)
    source_rows = len(registry)
    identifiers = registry["identifier"].tolist()
    blank_ids = [index for index, value in enumerate(identifiers) if not value.strip()]
    if blank_ids:
        raise DescriptorWorkflowError(
            "Registry contains blank identifiers at source rows: "
            + ", ".join(map(str, blank_ids))
        )
    duplicate_ids = sorted(
        value for value, count in Counter(identifiers).items() if count > 1
    )
    if duplicate_ids:
        raise DescriptorWorkflowError(
            "Registry contains duplicate identifiers: " + ", ".join(duplicate_ids)
        )

    has_validity = "valid_smiles" in registry.columns
    validity = (
        registry["valid_smiles"].map(_valid_flag)
        if has_validity
        else pd.Series([True] * len(registry), index=registry.index)
    )
    reasons: Counter[str] = Counter()
    if has_validity:
        status_column = (
            registry["mol_parse_status"]
            if "mol_parse_status" in registry.columns
            else pd.Series(["invalid_or_excluded"] * len(registry), index=registry.index)
        )
        for status in status_column[~validity]:
            reasons[str(status) or "invalid_or_excluded"] += 1

    selected = registry.loc[validity].copy()
    selection_source = "all_eligible_registry_rows"
    requested_ids: list[str] | None = None
    if sampled:
        sample_path = get_path("tanimoto", tag, "samples", "sampled_ids.csv")
        if not os.path.exists(sample_path):
            raise DescriptorWorkflowError(
                f"Sampled IDs not found: {sample_path}. Run sampling first."
            )
        sampled_frame = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
        if "id" not in sampled_frame.columns:
            raise DescriptorWorkflowError("sampled_ids.csv must contain an 'id' column")
        requested_ids = sampled_frame["id"].tolist()
        if not requested_ids:
            raise DescriptorWorkflowError("sampled_ids.csv selects no identifiers")
        if any(not value.strip() for value in requested_ids):
            raise DescriptorWorkflowError("sampled_ids.csv contains a blank identifier")
        duplicate_samples = sorted(
            value for value, count in Counter(requested_ids).items() if count > 1
        )
        if duplicate_samples:
            raise DescriptorWorkflowError(
                "sampled_ids.csv contains duplicate identifiers: "
                + ", ".join(duplicate_samples)
            )
        indexed = registry.set_index("identifier", drop=False)
        missing = [value for value in requested_ids if value not in indexed.index]
        if missing:
            raise DescriptorWorkflowError(
                "sampled_ids.csv references missing registry identifiers: "
                + ", ".join(missing)
            )
        # Sampling can narrow the eligible registry population, not override it.
        # Reject the entire request rather than silently dropping requested rows.
        eligible_indexed = selected.set_index("identifier", drop=False)
        excluded = [value for value in requested_ids if value not in eligible_indexed.index]
        if excluded:
            details = ", ".join(
                f"{value!r} ({indexed.at[value, 'mol_parse_status'] or 'invalid_or_excluded'})"
                if "mol_parse_status" in indexed.columns
                else f"{value!r} (invalid_or_excluded)"
                for value in excluded
            )
            raise DescriptorWorkflowError(
                "sampled_ids.csv references ineligible registry identifiers: " + details
            )
        selected = eligible_indexed.loc[requested_ids].reset_index(drop=True)
        selection_source = "sampled_ids_order"

    if selected.empty:
        raise DescriptorWorkflowError("The selected registry subset is empty")

    inputs = []
    field_counts: Counter[str] = Counter()
    input_records = []
    for _, row in selected.iterrows():
        identifier = row["identifier"]
        canonical = row.get("canonical_smiles", "")
        if isinstance(canonical, str) and canonical.strip():
            smiles = canonical
            field = "canonical_smiles"
        else:
            smiles = row["SMILES"]
            field = "SMILES"
        inputs.append(MoleculeInput(identifier, smiles))
        field_counts[field] += 1
        input_records.append({
            "identifier": identifier,
            "engine_smiles_field": field,
            "engine_smiles": smiles,
            "registry_original_smiles": row["SMILES"],
            "registry_canonical_smiles": canonical,
            "registry_valid_smiles": (
                _valid_flag(row.get("valid_smiles", True))
                if has_validity else None
            ),
            "registry_parse_status": row.get("mol_parse_status", None),
            "registry_source_row": row.get("source_row", None),
        })

    audit_core = {
        "tag": tag,
        "registry_path": str(resolve_registry_csv(tag)),
        "source_row_count": source_rows,
        "eligible_row_count": int(validity.sum()),
        "excluded_row_count": int((~validity).sum()),
        "excluded_reason_counts": dict(sorted(reasons.items())),
        "selection_source": selection_source,
        "sampled": sampled,
        "requested_sample_ids": requested_ids,
        "selected_count": len(inputs),
        "selected_identifiers": [item.identifier for item in inputs],
        "engine_smiles_field_counts": dict(sorted(field_counts.items())),
        "records": input_records,
    }
    audit_core["canonical_sha256"] = _canonical_sha256(audit_core)
    return tuple(inputs), audit_core


def _result_table(batch: BatchResult) -> pd.DataFrame:
    output_names = [item.definition.output_name for item in batch.resolved_profile.descriptors]
    rows = []
    for molecule in batch.molecules:
        row: dict[str, object] = {
            "SMILES": molecule.raw_smiles,
            "identifier": molecule.identifier,
        }
        row.update({
            output_name: (
                cell.value
                if cell.status is DescriptorResultStatus.CALCULATED
                else None
            )
            for output_name, cell in zip(output_names, molecule.descriptors)
        })
        rows.append(row)
    return pd.DataFrame(rows, columns=["SMILES", "identifier", *output_names])


def _source_control_state() -> dict[str, object]:
    """Report a local source checkout, never an enclosing installation's Git HEAD."""
    unknown: dict[str, object] = {"commit": None, "dirty": None}
    try:
        module = Path(__file__).resolve()
        root = module.parents[2]
        # A .git file is also valid for linked worktrees and submodules.
        if not (root / ".git").exists():
            return unknown
        # Do not let a caller's Git repository/index overrides redirect these
        # queries to an unrelated working tree.
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args], cwd=root, env=env, check=True,
                capture_output=True, encoding="utf-8", timeout=5,
            ).stdout

        if Path(git("rev-parse", "--show-toplevel").rstrip("\r\n")).resolve() != root:
            return unknown
        # A newly created/untracked module or an installed package copied into
        # a checkout cannot be attributed to its HEAD merely by location.
        git("ls-files", "--error-unmatch", "--", module.relative_to(root).as_posix())
        commit = git("rev-parse", "--verify", "HEAD^{commit}").strip()
        dirty = bool(git("status", "--porcelain=v1", "--untracked-files=normal"))
        return {"commit": commit, "dirty": dirty}
    except (OSError, ValueError, subprocess.SubprocessError):
        return unknown


def _selection_provenance(batch: BatchResult) -> dict[str, object]:
    profile = batch.resolved_profile.definition
    groups = group_selection_evidence(batch.descriptor_ids)
    has_partial_group = False
    for group in groups.values():
        assert isinstance(group, dict)
        if not group["complete"]:
            has_partial_group = True
            break
    return {
        "characterization_revision": CHARACTERIZATION_REVISION,
        "selection_rationale": profile.selection_rationale or None,
        "group_selection": groups,
        "partial_group_rationale": (
            profile.selection_rationale
            if has_partial_group
            else None
        ),
        "resolver_warnings": list(batch.resolved_profile.warnings),
    }


def _complete(batch: BatchResult) -> bool:
    return bool(batch.molecules) and all(
        molecule.valid
        and all(
            cell.status is DescriptorResultStatus.CALCULATED
            for cell in molecule.descriptors
        )
        for molecule in batch.molecules
    )


def _strict_charge_gate_passes(
    batch: BatchResult,
    evidence,
    probes,
    charge_descriptor_ids: tuple[str, ...],
    execution_context_sha256: str,
    engine_batch_sha256: str,
) -> bool:
    """Validate in-memory charge evidence without changing the strict batch."""

    from .descriptors.descriptor_diagnostics import EvidenceStatus, _replay_values

    selected_positions = tuple(
        position
        for position, item in enumerate(batch.resolved_profile.descriptors)
        if item.definition.identifier in charge_descriptor_ids
    )
    expected = tuple(
        (molecule_position, descriptor_position, molecule, molecule.descriptors[descriptor_position])
        for molecule_position, molecule in enumerate(batch.molecules)
        for descriptor_position in selected_positions
    )
    if len(evidence) != len(expected) or len(probes) != len(batch.molecules):
        return False
    probe_ids = tuple(probe.probe_id for probe in probes)
    if len(set(probe_ids)) != len(probe_ids):
        return False
    probe_by_id = {probe.probe_id: probe for probe in probes}
    molecule_links: dict[int, str] = {}

    for item, (molecule_position, descriptor_position, molecule, cell) in zip(
        evidence, expected
    ):
        evaluations = item.rule_evaluations
        if not (
            item.molecule_id == molecule.identifier
            and item.molecule_position == molecule_position
            and item.descriptor_position == descriptor_position
            and item.descriptor_result is cell
            and item.execution_context_sha256 == execution_context_sha256
            and item.engine_batch_sha256 == engine_batch_sha256
            and len(evaluations) == 1
        ):
            return False
        evaluation = evaluations[0]
        if not (
            evaluation.rule_id == "D06-CHG-01"
            and evaluation.rule_revision == "1"
            and evaluation.evidence_status is EvidenceStatus.NOT_TRIGGERED
            and isinstance(evaluation.shared_probe_id, str)
            and evaluation.shared_probe_id in probe_by_id
        ):
            return False
        probe = probe_by_id[evaluation.shared_probe_id]
        if molecule_position in molecule_links:
            if molecule_links[molecule_position] != probe.probe_id:
                return False
        else:
            if not (
                probe.molecule_position == molecule_position
                and probe.molecule_id == molecule.identifier
                and probe.error is None
                and len(probe.observations) == molecule.atom_count
                and tuple(observation.atom_position for observation in probe.observations)
                == tuple(range(molecule.atom_count))
                and all(
                    observation.kind.value == "finite"
                    and type(observation.atomic_number) is int
                    and observation.atomic_number > 0
                    and type(observation.value) in (int, float)
                    and math.isfinite(observation.value)
                    and observation.error_detail is None
                    for observation in probe.observations
                )
                and tuple(replay.descriptor_id for replay in probe.replay_values)
                == charge_descriptor_ids
                and all(
                    replay.kind.value == "finite"
                    and type(replay.value) in (int, float)
                    and math.isfinite(replay.value)
                    for replay in probe.replay_values
                )
            ):
                return False
            if _replay_values(tuple(observation.value for observation in probe.observations)) != probe.replay_values:
                return False
            molecule_links[molecule_position] = probe.probe_id
        replay = next(
            entry
            for entry in probe.replay_values
            if entry.descriptor_id == cell.descriptor_id
        )
        if replay.value != cell.value:
            return False

    return set(molecule_links.values()) == set(probe_ids)


def _strict_charge_gate_document(
    batch: BatchResult,
    inputs: tuple[MoleculeInput, ...],
) -> dict[str, object] | None:
    """Collect the approved charge gate once for an eligible strict batch."""

    from .descriptors.descriptor_diagnostics import (
        PARTIAL_CHARGE_RULE,
        _collect_partial_charge_diagnostics,
    )

    charge_descriptor_ids = PARTIAL_CHARGE_RULE.descriptor_ids
    selected_positions = tuple(
        position
        for position, item in enumerate(batch.resolved_profile.descriptors)
        if item.definition.identifier in charge_descriptor_ids
    )
    if not selected_positions:
        return None
    execution_context_sha256 = batch.context.canonical_sha256
    engine_batch_sha256 = batch.canonical_sha256
    all_evidence, probes = _collect_partial_charge_diagnostics(
        batch,
        inputs,
        execution_context_sha256,
        engine_batch_sha256,
    )
    charge_evidence = tuple(
        item for item in all_evidence if item.descriptor_position in selected_positions
    )
    passed = _strict_charge_gate_passes(
        batch,
        charge_evidence,
        probes,
        charge_descriptor_ids,
        execution_context_sha256,
        engine_batch_sha256,
    )
    return {
        "schema_version": "1.0",
        "rule_id": PARTIAL_CHARGE_RULE.rule_id,
        "rule_revision": PARTIAL_CHARGE_RULE.revision,
        "decision": "passed" if passed else "blocked",
        "engine_batch_sha256": engine_batch_sha256,
        "execution_context_sha256": execution_context_sha256,
        "cell_evidence": [item.to_dict() for item in charge_evidence],
        "charge_probes": [probe.to_dict() for probe in probes],
    }


def _artifact_document(
    batch: BatchResult,
    registry_audit: dict[str, object],
    table: pd.DataFrame,
    *,
    artifact_status: str,
    consumer_ready: bool,
    profile_file_sha256: str | None,
    csv_sha256: str,
    strict_charge_gate: dict[str, object] | None = None,
) -> dict[str, object]:
    document = {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "artifact_type": "hddflyzer_descriptor_calculation",
        "artifact_status": artifact_status,
        "consumer_ready": consumer_ready,
        "execution_mode": batch.execution_mode.value,
        "registry_audit": registry_audit,
        "input_canonical_sha256": registry_audit["canonical_sha256"],
        "profile_file_sha256": profile_file_sha256,
        "selection_provenance": _selection_provenance(batch),
        "source_control": _source_control_state(),
        "engine_result_canonical_sha256": batch.canonical_sha256,
        "output_table": {
            "columns": list(table.columns),
            "row_count": len(table),
            "csv_byte_sha256": csv_sha256,
            "null_cells": int(table.isna().sum().sum()),
        },
        "engine_result": batch.to_dict(),
    }
    if strict_charge_gate is not None:
        document["strict_charge_gate"] = strict_charge_gate
    return document


def _write_staged_artifacts(
    directory: str | Path,
    batch: BatchResult,
    registry_audit: dict[str, object],
    *,
    artifact_status: str,
    consumer_ready: bool,
    profile_file_sha256: str | None,
    save_pickle: bool,
    strict_charge_gate: dict[str, object] | None = None,
) -> tuple[dict[str, Path], dict[str, object]]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    table = _result_table(batch)
    csv_path = directory / FEATURES_FILENAME
    table.to_csv(csv_path, index=False, lineterminator="\n")
    csv_sha256 = _sha256_file(csv_path)

    result_document = _artifact_document(
        batch,
        registry_audit,
        table,
        artifact_status=artifact_status,
        consumer_ready=consumer_ready,
        profile_file_sha256=profile_file_sha256,
        csv_sha256=csv_sha256,
        strict_charge_gate=strict_charge_gate,
    )
    result_path = directory / RESULTS_FILENAME
    _strict_json(result_path, result_document)
    result_sha256 = _sha256_file(result_path)

    files = {
        "csv": csv_path,
        "results": result_path,
    }
    if save_pickle:
        pickle_path = directory / PICKLE_FILENAME
        table.to_pickle(pickle_path)
        files["pickle"] = pickle_path

    profile = batch.resolved_profile.definition
    output_names = [item.definition.output_name for item in batch.resolved_profile.descriptors]
    metadata = {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "artifact_status": artifact_status,
        "consumer_ready": consumer_ready,
        "execution_mode": batch.execution_mode.value,
        "tag": registry_audit["tag"],
        "sampled": bool(registry_audit["sampled"]),
        "n_compounds": len(batch.molecules),
        "n_features": len(output_names),
        "identity_columns": ["SMILES", "identifier"],
        "descriptor_columns": output_names,
        "profile": {
            "identifier": profile.identifier,
            "type": profile.profile_type.value,
            "version": profile.version,
            "status": profile.status.value,
            "fingerprint": batch.context.profile_fingerprint,
        },
        "selection_provenance": _selection_provenance(batch),
        "engine_schema_version": batch.to_dict()["schema_version"],
        "engine_result_canonical_sha256": batch.canonical_sha256,
        "status_counts": batch.status_counts,
        "calculated_zero_count": batch.calculated_zero_count,
        "input_canonical_sha256": registry_audit["canonical_sha256"],
        "file_byte_sha256": {
            FEATURES_FILENAME: csv_sha256,
            RESULTS_FILENAME: result_sha256,
            **(
                {PICKLE_FILENAME: _sha256_file(files["pickle"])}
                if "pickle" in files else {}
            ),
        },
        "files": {key: path.name for key, path in files.items()},
    }
    metadata_path = directory / METADATA_FILENAME
    _strict_json(metadata_path, metadata)
    files["metadata"] = metadata_path
    return files, metadata


def _publish_segregated(
    features_dir: Path,
    staged_dir: Path,
    batch: BatchResult,
    category: str,
    input_sha256: str,
) -> Path:
    root = features_dir / category
    root.mkdir(parents=True, exist_ok=True)
    # Calculation identity does not include all publication options or provenance.
    # Keep each attempt independently; equal calculation hashes do not authorize
    # discarding evidence (for example, a requested pickle or a new rationale).
    target = root / f"{batch.canonical_sha256[:20]}-{input_sha256[:20]}-{uuid4().hex}"
    if target.exists():
        raise FileExistsError(f"Descriptor evidence destination already exists: {target}")
    os.replace(staged_dir, target)
    return target


def _publish_normal(
    tag: str,
    features_dir: Path,
    staged_dir: Path,
    files: dict[str, Path],
    metadata: dict[str, object],
    *,
    save_pickle: bool,
) -> None:
    # Backups stay outside results/<tag> so manifest enumeration cannot expose
    # transactional files, while remaining on the same filesystem.
    dataset_root = Path(get_dataset_path(tag))
    backup_dir = Path(tempfile.mkdtemp(
        prefix=".hddflyzer-descriptor-backup-",
        dir=dataset_root.parent,
    ))
    manifest = Path(get_dataset_path(tag, "manifest.json"))
    summary = Path(get_dataset_path(tag, "workflow_summary.md"))
    targets = {
        key: features_dir / path.name for key, path in files.items()
    }
    stale_pickle = features_dir / PICKLE_FILENAME
    protected = [*targets.values(), manifest, summary]
    if not save_pickle:
        protected.append(stale_pickle)
    backups: dict[Path, Path] = {}
    # Record potential changes before each operation: a write can fail or be
    # interrupted after it has already changed its destination.
    touched: list[Path] = []
    retain_backups = False
    try:
        # Complete non-destructive backups before changing any destination.
        # In particular, update_manifest must still see the previous manifest.
        for target in protected:
            if target.exists():
                backup = backup_dir / f"{len(backups):03d}-{target.name}"
                shutil.copy2(target, backup)
                backups[target] = backup
        for key, source in files.items():
            if key == "attempt_status":
                continue
            target = targets[key]
            touched.append(target)
            os.replace(source, target)
        if not save_pickle and stale_pickle in backups:
            touched.append(stale_pickle)
            stale_pickle.unlink()
        metadata["tag"] = tag
        _strict_json(targets["metadata"], metadata)
        # The manifest writer can change both files before raising.
        touched.extend((manifest, summary))
        update_manifest(
            tag,
            "chem.features",
            [str(path) for path in targets.values()],
            metadata,
        )
        # Only the final successful promotion makes the new matrix current.
        touched.append(targets["attempt_status"])
        os.replace(files["attempt_status"], targets["attempt_status"])
    except BaseException as exc:
        failures: list[str] = []
        # Default to retaining evidence until rollback has completed. This also
        # protects backups if rollback is itself unexpectedly interrupted.
        retain_backups = bool(touched)
        for target in reversed(touched):
            try:
                if target in backups:
                    os.replace(backups[target], target)
                else:
                    target.unlink(missing_ok=True)
            except BaseException as restore_exc:
                failures.append(
                    f"{target}: {type(restore_exc).__name__}: {restore_exc}"
                )
        retain_backups = bool(failures)
        if failures:
            message = (
                f"Descriptor publication failed; rollback incomplete: {exc}. "
                f"Recovery directory retained: {backup_dir}. "
                f"Restoration failures: {'; '.join(failures)}"
            )
        else:
            message = (
                f"Descriptor publication failed and prior outputs were restored: {exc}"
            )
        if not isinstance(exc, Exception):
            # Keep cancellation semantics while reporting incomplete recovery.
            exc.add_note(message)
            raise
        raise ArtifactPublicationError(message) from exc
    finally:
        shutil.rmtree(staged_dir, ignore_errors=True)
        if not retain_backups:
            shutil.rmtree(backup_dir, ignore_errors=True)


def _mark_noncurrent_strict_attempt(
    features_dir: Path,
    batch: BatchResult | None,
    *,
    status: str,
    evidence_path: str | None = None,
    error: Exception | None = None,
) -> None:
    """Publish a non-current attempt marker without truncating its predecessor."""

    document = {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "latest_strict_attempt": status,
        "consumer_ready": False,
        "engine_result_canonical_sha256": batch.canonical_sha256 if batch is not None else None,
        "evidence_path": evidence_path,
        "previous_normal_output_is_current": False,
    }
    if error is not None:
        document["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    with tempfile.NamedTemporaryFile(
        dir=features_dir, prefix=".descriptor-status-", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        _strict_json(temporary, document)
        os.replace(temporary, features_dir / ATTEMPT_STATUS_FILENAME)
    finally:
        temporary.unlink(missing_ok=True)


def run_descriptor_workflow(
    tag: str,
    *,
    profile: str | ProfileDefinition | None = None,
    profile_file: str | Path | None = None,
    sampled: bool = False,
    save_pickle: bool = False,
    diagnostic: bool = False,
) -> bool:
    """Calculate one explicit configuration through the unified engine."""

    try:
        tag = validate_tag(tag)
        definition, profile_file_sha256 = resolve_profile_selection(
            profile, profile_file=profile_file
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"[ERROR] {exc}")
        return False

    return _run_resolved_descriptor_workflow(
        tag, definition, profile_file_sha256=profile_file_sha256,
        sampled=sampled, save_pickle=save_pickle, diagnostic=diagnostic,
    )


def _run_resolved_descriptor_workflow(
    tag: str,
    definition: ProfileDefinition,
    *,
    profile_file_sha256: str | None = None,
    sampled: bool = False,
    save_pickle: bool = False,
    diagnostic: bool = False,
) -> bool:
    """Shared execution boundary for a selected profile and its source digest."""

    try:
        tag = validate_tag(tag)
        if not isinstance(definition, ProfileDefinition):
            raise DescriptorWorkflowError("An explicit descriptor configuration is required")
        catalog = build_full_catalog()
        mode = ExecutionMode.DIAGNOSTIC if diagnostic else ExecutionMode.STRICT
        # Resolve before touching registry data or entering the calculation
        # loop. The engine resolves the same immutable configuration again as
        # its own defensive boundary; no workflow-local eligibility policy is
        # introduced here.
        resolve_profile(
            definition,
            catalog,
            require_executable=not diagnostic,
            capabilities=frozenset({"molecule", "molecule_2d"}),
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"[ERROR] {exc}")
        return False

    features_dir = Path(get_features_path(tag))
    try:
        features_dir.mkdir(parents=True, exist_ok=True)
        if not diagnostic:
            # A valid strict request must invalidate the previous result before
            # any registry access or calculation. If this write fails, abort
            # before starting the attempt; never calculate with a current marker.
            _mark_noncurrent_strict_attempt(features_dir, None, status="in_progress")
    except (OSError, ValueError, TypeError) as exc:
        print(f"[ERROR] Descriptor attempt not started: {exc}")
        return False

    batch = None
    staged_dir = None
    try:
        inputs, registry_audit = load_feature_inputs(tag, sampled=sampled)
        input_sha256 = registry_audit["canonical_sha256"]
        if not isinstance(input_sha256, str):
            raise DescriptorWorkflowError(
                "Registry audit canonical SHA-256 must be a string"
            )
        batch = DescriptorEngine(catalog).calculate_batch(
            inputs,
            definition,
            mode=mode,
        )
        # Keep staging outside the dataset inventory, like publication backups.
        staged_dir = Path(tempfile.mkdtemp(
            prefix=".descriptor-attempt-", dir=Path(get_dataset_path(tag)).parent
        ))
        shutil.rmtree(staged_dir)
        complete = _complete(batch)
        strict_charge_gate = None
        if complete and not diagnostic:
            strict_charge_gate = _strict_charge_gate_document(batch, tuple(inputs))
        charge_gate_blocked = (
            strict_charge_gate is not None
            and strict_charge_gate["decision"] != "passed"
        )
        artifact_status = (
            "diagnostic_complete" if diagnostic and complete
            else "diagnostic_partial" if diagnostic
            else "failed_diagnostic_gate" if charge_gate_blocked
            else "complete" if complete
            else "failed_incomplete"
        )
        files, metadata = _write_staged_artifacts(
            staged_dir,
            batch,
            registry_audit,
            artifact_status=artifact_status,
            consumer_ready=bool(complete and not diagnostic and not charge_gate_blocked),
            profile_file_sha256=profile_file_sha256,
            save_pickle=save_pickle,
            strict_charge_gate=strict_charge_gate,
        )
        if diagnostic:
            target = _publish_segregated(
                features_dir,
                staged_dir,
                batch,
                "diagnostic",
                input_sha256,
            )
            print(f"[OK] Diagnostic evidence recorded: {target}")
            print(f"     Complete cells: {complete}; status counts: {batch.status_counts}")
            return True
        if not complete:
            target = _publish_segregated(
                features_dir,
                staged_dir,
                batch,
                "failed",
                input_sha256,
            )
            _mark_noncurrent_strict_attempt(
                features_dir,
                batch,
                status="failed_incomplete",
                evidence_path=target.relative_to(features_dir).as_posix(),
            )
            print(f"[ERROR] Strict calculation is incomplete; evidence retained: {target}")
            print(f"        Status counts: {batch.status_counts}")
            return False
        if charge_gate_blocked:
            target = _publish_segregated(
                features_dir,
                staged_dir,
                batch,
                "failed",
                input_sha256,
            )
            _mark_noncurrent_strict_attempt(
                features_dir,
                batch,
                status="failed_diagnostic_gate",
                evidence_path=target.relative_to(features_dir).as_posix(),
            )
            print(f"[ERROR] Strict charge diagnostic gate blocked publication: {target}")
            return False
        status_path = staged_dir / ATTEMPT_STATUS_FILENAME
        _strict_json(status_path, {
            "schema_version": WORKFLOW_SCHEMA_VERSION,
            "latest_strict_attempt": "complete",
            "consumer_ready": True,
            "engine_result_canonical_sha256": batch.canonical_sha256,
            "previous_normal_output_is_current": True,
        })
        files["attempt_status"] = status_path
        _validate_staged_feature_files(
            staged_dir, metadata, engine_sha256=batch.canonical_sha256,
            input_sha256=input_sha256, save_pickle=save_pickle,
        )
        _publish_normal(
            tag,
            features_dir,
            staged_dir,
            files,
            metadata,
            save_pickle=save_pickle,
        )
    except (OSError, ValueError, TypeError) as exc:
        if not diagnostic:
            try:
                _mark_noncurrent_strict_attempt(
                    features_dir,
                    batch,
                    status=(
                        "publication_failed" if batch is not None
                        else "input_or_calculation_failed"
                    ),
                    error=exc,
                )
            except (OSError, ValueError, TypeError) as marker_exc:
                print(f"[ERROR] Could not write failed-attempt marker: {marker_exc}")
        print(f"[ERROR] {exc}")
        return False
    finally:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)

    print(f"[OK] {len(batch.molecules)} compounds, {len(batch.descriptor_ids)} features")
    print(f"     CSV : {features_dir / FEATURES_FILENAME}")
    return True


def inspection_document(kind: str) -> dict[str, object]:
    """Return the requested read-only catalog/profile view."""

    if kind == "catalog":
        return inspect_catalog()
    if kind == "profiles":
        return inspect_profiles()
    raise DescriptorWorkflowError("Inspection kind must be 'catalog' or 'profiles'")
