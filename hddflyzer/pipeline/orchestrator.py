# SPDX-License-Identifier: LGPL-3.0-or-later

"""Explicit pipeline runner for HDDFlyzer real-data workflows."""

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from hddflyzer.results import WorkflowRun, load_workflow_run
from hddflyzer.utils.naming import sanitize_tag

from .contracts import PipelineContext, StageResult
from .stages import default_stages


@dataclass(frozen=True)
class WorkflowExecution:
    """Complete programmatic result of a workflow execution.

    Attributes
    ----------
    tag : str
        Sanitized dataset tag that was executed.
    stage_results : list of StageResult
        Per-stage execution results returned by ``run_pipeline``.
    run : WorkflowRun or None
        Reconstructed workflow run when ``manifest.json`` could be loaded.
        ``None`` means execution produced stage results but the run could not
        be reconstructed.
    """

    tag: str
    stage_results: list[StageResult]
    run: WorkflowRun | None

    @property
    def ok(self) -> bool:
        """bool: Whether every recorded stage succeeded."""
        return all(result.ok for result in self.stage_results)

    @property
    def failed_stages(self) -> list[StageResult]:
        """list of StageResult: Stage results with ``ok`` set to ``False``."""
        return [result for result in self.stage_results if not result.ok]


def run_pipeline(
    tag: str,
    stage_names: Iterable[str] | None = None,
    include_sample: bool = True,
    include_dimred: bool = True,
    save_pickle: bool = False,
    continue_on_error: bool = False,
    profile=None,
    profile_file: str | None = None,
) -> list[StageResult]:
    """Run an ordered HDDFlyzer pipeline for a dataset tag.

    Parameters
    ----------
    tag : str
        Dataset tag to process.
    stage_names : iterable of str, optional
        Ordered stage names to run. Only None selects the default sequence.
        Explicit plans must be nonempty, unique and respect known dependencies
        among requested stages. Unrequested stages are never inserted.
    include_sample : bool, default=True
        Whether to include the Tanimoto sampling stage in the default stage
        sequence.
    include_dimred : bool, default=True
        Whether to include dimensionality-reduction stages in the default stage
        sequence.
    save_pickle : bool, default=False
        Whether stages that support optional pickle output should write it.
    continue_on_error : bool, default=False
        Whether to continue executing stages after a failed stage.

    Returns
    -------
    list of StageResult
        Per-stage results in execution order.

    Raises
    ------
    ValueError
        If an explicit stage plan is empty, unordered, duplicated, unknown,
        disabled by a skip option, or incompatible with known dependencies or
        consumer column requirements.

    Notes
    -----
    This function performs the file-based workflow and writes the normal
    HDDFlyzer outputs under ``results/<tag>/``. It returns stage status only;
    use ``execute_workflow`` when both status and reconstructed results are
    needed.
    """
    tag = sanitize_tag(tag)
    stages = default_stages(
        include_sample=include_sample,
        include_dimred=include_dimred,
    )
    if stage_names is not None:
        if isinstance(stage_names, (str, bytes, AbstractSet)):
            raise ValueError("Explicit pipeline stages must be an ordered iterable of names")
        requested = list(stage_names)
        if not requested:
            raise ValueError("Explicit pipeline stage plan must not be empty")
        if any(not isinstance(name, str) or not name.strip() for name in requested):
            raise ValueError("Explicit pipeline stage names must be nonempty strings")
        if len(set(requested)) != len(requested):
            raise ValueError("Explicit pipeline stage plan contains duplicate names")
        available = {stage.name: stage for stage in stages}
        missing = set(requested) - available.keys()
        if missing:
            raise ValueError(f"Unknown or disabled pipeline stages: {', '.join(sorted(missing))}")
        _validate_stage_order(requested)
        stages = [available[name] for name in requested]

    stage_ids = [stage.name for stage in stages]
    resolved_definition = None
    profile_file_sha256 = None
    if "chem.features" in stage_ids:
        from hddflyzer.chem.descriptor_workflow import resolve_profile_selection
        from hddflyzer.chem.descriptors import (
            Dimensionality,
            build_full_catalog,
            resolve_profile,
        )

        resolved_definition, profile_file_sha256 = resolve_profile_selection(
            profile, profile_file=profile_file
        )
        resolved = resolve_profile(
            resolved_definition,
            build_full_catalog(),
            require_executable=True,
            capabilities=frozenset({"molecule", "molecule_2d"}),
        )
        outside_boundary = [
            item.definition.identifier
            for item in resolved.descriptors
            if item.definition.dimensionality is not Dimensionality.ONE_D_TWO_D
        ]
        if outside_boundary:
            raise ValueError(
                "Pipeline strict calculation is limited to 1D/2D descriptors: "
                + ", ".join(outside_boundary)
            )
        _validate_stage_compatibility(stage_ids, {
            item.definition.output_name for item in resolved.descriptors
        })
    elif profile is not None or profile_file is not None:
        raise ValueError(
            "A descriptor profile is accepted only when chem.features is requested"
        )

    if "chem.features" not in stage_ids and _FEATURE_CONSUMERS.intersection(stage_ids):
        from hddflyzer.io import validate_features_artifacts

        metadata = validate_features_artifacts(tag)
        _validate_stage_compatibility(
            stage_ids,
            set(metadata["descriptor_columns"]),
        )

    context = PipelineContext(
        tag=tag,
        save_pickle=save_pickle,
        continue_on_error=continue_on_error,
        profile=resolved_definition,
        profile_file_sha256=profile_file_sha256,
    )

    results = []
    print(f"[INFO] Running pipeline for tag='{tag}'")
    for stage in stages:
        print(f"[PIPELINE] {stage.name}")
        if stage.name in _FEATURE_CONSUMERS:
            from hddflyzer.io import validate_features_artifacts

            try:
                metadata = validate_features_artifacts(tag)
                _validate_stage_compatibility(
                    [stage.name], set(metadata["descriptor_columns"])
                )
            except (FileNotFoundError, ValueError) as exc:
                result = StageResult(stage.name, False, str(exc))
                results.append(result)
                print(f"[ERROR] Pipeline blocked before {stage.name}: {exc}")
                break
        result = stage.run(context)
        results.append(result)
        if not result.ok and (
            not context.continue_on_error or stage.name == "chem.features"
        ):
            print(f"[ERROR] Pipeline stopped at stage: {stage.name}")
            break

    ok_count = sum(1 for result in results if result.ok)
    print(f"[DONE] {ok_count}/{len(results)} stages completed.")
    return results


_FEATURE_CONSUMERS = frozenset({
    "chem.curate_features", "chem.stats.base", "chem.stats.hddf",
    "chem.pruning", "dimred.pca", "dimred.tsne.features",
    "dimred.tsne.pruning", "dimred.umap.features", "dimred.umap.pruning",
})


def _validate_stage_order(stage_names: list[str]) -> None:
    """Reject inversions of known producer/consumer dependencies.

    Check only producers explicitly requested in this plan. Existing artifacts
    may supply omitted prerequisites; their validity is a separate check.
    No stages are inserted or reordered.
    """
    prerequisites = {
        name: {"data.prepare", "chem.features"}
        for name in _FEATURE_CONSUMERS
    }
    prerequisites.update({
        "annotate.npc": {"data.prepare"},
        "chem.tanimoto": {"data.prepare"},
        "chem.features": {"data.prepare"},
        "chem.sample": {"data.prepare", "chem.tanimoto"},
        "chem.pruning": {"data.prepare", "chem.features", "chem.stats.base"},
    })
    for name in ("dimred.tsne", "dimred.umap"):
        prerequisites[f"{name}.tanimoto"] = {
            "data.prepare", "annotate.npc", "chem.tanimoto",
        }
        prerequisites[f"{name}.pruning"].update({"chem.stats.base", "chem.pruning"})

    positions = {name: index for index, name in enumerate(stage_names)}
    for consumer in stage_names:
        for producer in sorted(prerequisites.get(consumer, ())):
            if producer in positions and positions[producer] > positions[consumer]:
                raise ValueError(
                    f"Invalid pipeline stage order: {producer} must precede {consumer}"
                )


def _validate_stage_compatibility(
    stage_names: list[str],
    descriptor_outputs: set[str],
) -> None:
    """Check necessary column requirements, not data-dependent feasibility."""
    def require_columns(stage: str, required) -> None:
        missing = set(required) - descriptor_outputs
        if missing:
            raise ValueError(
                f"Stage {stage} is incompatible with the selected representation; "
                "missing columns: " + ", ".join(sorted(missing))
            )

    def require_count(stage: str, columns, minimum: int, space: str) -> None:
        if len(columns) < minimum:
            raise ValueError(
                f"Stage {stage} is incompatible with the selected representation; "
                f"requires at least {minimum} {space} descriptors, found {len(columns)}"
            )

    for stage in stage_names:
        if stage == "chem.stats.hddf":
            from hddflyzer.chem.stats import HDDF_COLUMNS

            require_columns(stage, HDDF_COLUMNS)
        elif stage == "chem.stats.base":
            from hddflyzer.config import (
                EXCLUDED_CATEGORIES,
                EXCLUDED_DESCRIPTORS,
                load_descriptor_config,
            )

            required, _ = load_descriptor_config(
                excluded_categories=EXCLUDED_CATEGORIES,
                excluded_descriptors=EXCLUDED_DESCRIPTORS,
            )
            require_columns(stage, required)
        elif stage in {"dimred.pca", "dimred.tsne.features", "dimred.umap.features"}:
            from hddflyzer.utils.descriptors import categorize_descriptors

            try:
                categories = categorize_descriptors(
                    sorted(descriptor_outputs), require_complete=True, identity_columns=(),
                )
            except ValueError as exc:
                raise ValueError(f"Stage {stage}: {exc}") from exc
            if stage == "dimred.pca":
                from hddflyzer.dimred.pca import PCA_COLOR_COLUMNS

                require_columns(stage, PCA_COLOR_COLUMNS)
                require_count(stage, categories["all_base"], 2, "BASE")
                require_count(stage, categories["hddf"], 2, "HDDF")
            else:
                require_count(stage, categories["all_included"], 2, "recognized")
        elif stage in {"dimred.tsne.pruning", "dimred.umap.pruning"}:
            # The actual selected subset and its provenance are separate
            # prerequisites. Fewer than two input columns can never suffice.
            require_count(stage, descriptor_outputs, 2, "input")


def run_workflow(
    tag: str,
    stage_names: Iterable[str] | None = None,
    include_sample: bool = True,
    include_dimred: bool = True,
    save_pickle: bool = False,
    continue_on_error: bool = False,
    profile=None,
    profile_file: str | None = None,
) -> WorkflowRun:
    """Run a pipeline and return the reconstructed workflow run.

    Parameters
    ----------
    tag : str
        Dataset tag to process.
    stage_names : iterable of str, optional
        Ordered stage names to run. Only None selects the default sequence.
        Explicit plans must be nonempty, unique and respect known dependencies
        among requested stages. Unrequested stages are never inserted.
    include_sample : bool, default=True
        Whether to include the Tanimoto sampling stage.
    include_dimred : bool, default=True
        Whether to include dimensionality-reduction stages.
    save_pickle : bool, default=False
        Whether stages that support optional pickle output should write it.
    continue_on_error : bool, default=False
        Whether to continue after failed stages.

    Returns
    -------
    WorkflowRun
        Reconstructed run loaded from ``results/<tag>/manifest.json``.

    Raises
    ------
    RuntimeError
        If one or more stages fail and ``continue_on_error`` is ``False``.
    FileNotFoundError
        If the run manifest cannot be found after execution.
    ValueError
        If the run manifest is invalid or cannot be reconstructed.
    """
    results = run_pipeline(
        tag=tag,
        stage_names=stage_names,
        include_sample=include_sample,
        include_dimred=include_dimred,
        save_pickle=save_pickle,
        continue_on_error=continue_on_error,
        profile=profile,
        profile_file=profile_file,
    )
    failed = [result.name for result in results if not result.ok]
    if failed and not continue_on_error:
        raise RuntimeError(
            "Workflow failed in stages: " + ", ".join(failed)
        )
    return load_workflow_run(sanitize_tag(tag))


def execute_workflow(
    tag: str,
    stage_names: Iterable[str] | None = None,
    include_sample: bool = True,
    include_dimred: bool = True,
    save_pickle: bool = False,
    continue_on_error: bool = False,
    profile=None,
    profile_file: str | None = None,
) -> WorkflowExecution:
    """Run a pipeline and return execution status plus reconstructed results.

    Parameters
    ----------
    tag : str
        Dataset tag to process.
    stage_names : iterable of str, optional
        Ordered stage names to run. Only None selects the default sequence.
        Explicit plans must be nonempty, unique and respect known dependencies
        among requested stages. Unrequested stages are never inserted.
    include_sample : bool, default=True
        Whether to include the Tanimoto sampling stage.
    include_dimred : bool, default=True
        Whether to include dimensionality-reduction stages.
    save_pickle : bool, default=False
        Whether stages that support optional pickle output should write it.
    continue_on_error : bool, default=False
        Whether to continue after failed stages.

    Returns
    -------
    WorkflowExecution
        Execution object containing stage results, global success status, and
        the reconstructed ``WorkflowRun`` when available.

    Notes
    -----
    ``execute_workflow`` is the common programmatic contract used by the CLI.
    It does not hide stage failures; inspect ``execution.stage_results`` and
    ``execution.ok`` for status.
    """
    clean_tag = sanitize_tag(tag)
    stage_results = run_pipeline(
        tag=tag,
        stage_names=stage_names,
        include_sample=include_sample,
        include_dimred=include_dimred,
        save_pickle=save_pickle,
        continue_on_error=continue_on_error,
        profile=profile,
        profile_file=profile_file,
    )
    try:
        run = load_workflow_run(clean_tag)
    except (FileNotFoundError, ValueError):
        run = None
    return WorkflowExecution(
        tag=clean_tag,
        stage_results=stage_results,
        run=run,
    )
