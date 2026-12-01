# API Overview and Reference

This page shows how to use HDDFlyzer programmatically from Python, then lists
the current public API surface generated from NumPy-style docstrings.

HDDFlyzer is local pre-release research software. The objects below represent
the supported Python surface at this stage; internal helpers are intentionally
not listed here.

---

## API Layers

| Layer | Purpose |
|---|---|
| Descriptors | Inspect catalogs/profiles and calculate structured in-memory scalar results. |
| Pipeline | Execute the workflow and inspect execution summaries. |
| Results | Reconstruct completed runs and select generated artifacts. |
| Science | Wrap loaded artifacts as descriptor, similarity, or projection spaces. |
| Visualization | Resolve visualization inputs and plot from reconstructed results. |

## Execute a Workflow from Python

The workflow engine can be called from Python at three levels of control:

```python
from hddflyzer.chem.descriptors import ProfileStatus, make_custom_profile
from hddflyzer.pipeline import execute_workflow, run_workflow, run_pipeline

profile = make_custom_profile(
    ["MW", "RingCount"],
    identifier="api-example",
    version="1",
    status=ProfileStatus.EXECUTABLE,
)

# High-level: returns WorkflowExecution
execution = execute_workflow(
    "aocd", stage_names=["chem.features"], profile=profile
)

# Mid-level: returns reconstructed WorkflowRun
run = run_workflow("aocd", stage_names=["chem.features"], profile=profile)

# Low-level: returns list[StageResult]
results = run_pipeline("aocd", stage_names=["chem.features"], profile=profile)
```

The same explicit configuration can be supplied with `profile_file=...`
instead of `profile=...`. The file is parsed and hashed from the same bytes;
its digest is retained through pipeline execution. Explicit plans preserve
order, reject duplicates and known dependency inversions or column
incompatibilities, and never insert omitted stages. The historical full
sequence is not a universal strict plan. See [Usage](usage.md#running-the-workflow)
for consumer prerequisites.

## Reconstruct Completed Runs

Completed runs can be reconstructed from `results/<tag>/manifest.json`:

```python
from hddflyzer.results import load_workflow_run

run = load_workflow_run("aocd")

run.workflow_contract
run.outputs(category="chem")
run.outputs(category="dimred")
```

The reconstructed run exposes the workflow contract, current outputs, output
categories, artifact metadata, and semantic artifact selectors. A manifest
is an inventory, not proof that every listed artifact is current or valid.

## Select and Load Artifacts

Artifacts can be selected by semantic kind:

```python
artifact = run.artifact(
    kind="descriptor_table",
    category="chem",
    operation="chem.features",
)

loaded = run.load_artifact(
    kind="descriptor_table",
    category="chem",
    operation="chem.features",
)

loaded.data
loaded.metadata
```

Use `required="path/fragment.csv"` when a kind/category query needs
disambiguation.

Canonical intrinsic descriptor-table loading validates the current attempt,
metadata, serialized engine result, and matrix cell correspondence. Diagnostic
and failed evidence is not an ordinary descriptor table. Explicit pickle
loading requires trusted files and `allow_pickle=True`. Generic file reads
and explicit legacy access are not equivalent to verified intrinsic loading.
BASE/HDDF statistics, pruning and pruning-mode projections have additional
parent-product provenance checks. Loaded objects are snapshots; these
checks do not certify all derived products or detect external source edits.

Supported artifact kinds include:

| Kind | Description |
|---|---|
| `molecule_registry` | Canonical molecule registry |
| `descriptor_table` | Molecular descriptor matrix |
| `tanimoto_matrix` | Pairwise Tanimoto similarity |
| `projection_coordinates` | PCA / t-SNE / UMAP coordinates |
| `figure` | Generated plot files |
| `metadata` | Operation metadata |
| `workflow_summary` | Human-readable run summary |
| `unknown` | Unclassified artifact |

## Scientific Views

Loaded artifacts can be wrapped as lightweight scientific spaces:

- `DescriptorSpace`
- `SimilaritySpace`
- `ProjectionSpace`

`WorkflowRun` can load scientific views over existing artifacts:

```python
descriptors = run.descriptor_space(
    category="chem",
    operation="chem.features",
)

similarity = run.similarity_space(category="chem")

projection = run.projection_space(
    category="dimred",
    operation="dimred.pca",
)
```

These views expose molecule identifiers when available:

```python
descriptors.molecule_ids
similarity.molecule_ids
projection.molecule_ids
```

These views operate on existing artifacts. They do not recalculate descriptors,
similarity matrices, or projections, and they do not create plots.

The science layer also provides molecule identity helpers, cross-space
alignment, structural metrics, descriptor-projection correlation, neighborhood
preservation, and group comparison for explicitly defined groups.

## Alignment and Science Helpers

```python
from hddflyzer.science import (
    align_spaces,
    compare_descriptor_groups,
    descriptor_projection_correlations,
    projection_neighborhood_preservation,
    similarity_projection_correlation,
    similarity_projection_neighbor_overlap,
)

descriptors_aligned, projection_aligned = align_spaces(descriptors, projection)

global_corr      = similarity_projection_correlation(similarity, projection)
neighbor_overlap = similarity_projection_neighbor_overlap(similarity, projection, k=10)
desc_ranking     = descriptor_projection_correlations(descriptors, projection)
local_preserv    = projection_neighborhood_preservation(similarity, projection, k=10)
group_diff       = compare_descriptor_groups(descriptors, labels="class_label")
```

!!! note "Science helpers operate on existing artifacts"
    These helpers operate on existing artifacts. They do not recalculate
    descriptors, similarity, or projections; do not generate plots; and do not
    perform automatic clustering, enrichment, or chemical interpretation.

## Visualization from Reconstructed Results

```python
from hddflyzer.viz import resolve_viz_inputs, plot_hddf_scatters

inputs = resolve_viz_inputs(
    run,
    kind="descriptor_table",
    category="chem",
    required="features/full/features.csv",
)

plot_hddf_scatters(inputs)
```

`plot_hddf_scatters()` also accepts a loaded descriptor-table artifact directly.
It requires a compatible HDDF table, not the two-column example above.
Canonical descriptor inputs are revalidated at this visualization boundary.

---

## Descriptor Architecture

The descriptor subsystem separates provider discovery, immutable descriptor
definitions with orthogonal scientific facets, the ordered catalog, explicit
versioned configurations, deterministic resolution, and the reusable
calculation engine. `DescriptorCatalog.register()` accepts new scalar
`DescriptorDefinition` instances without requiring changes to the engine loop.
Stable IDs and aliases are resolved centrally, and duplicate identities,
ambiguous aliases, and output-name collisions are rejected.

`build_full_catalog_reconciliation()` discovers the installed RDKit registry,
preserves historical identities, and returns its inventory, mappings, and
catalog. Discovery, registration, availability, implementation evidence, and
scientific approval remain independent states. A callable being present is
not evidence that its values are scientifically validated.
`inspect_catalog()` marks archived locators for the unsupported historical
topological calls, derived formulas and HDDF candidates with
`historical_implementation_reference: true`. These are references to former
implementations, not callable targets in the current engine. Their original
strings are retained for comparison with historical fingerprints.

Profiles are ordered selections of catalog references and fixed parameter
overrides. `resolve_profile()` preserves that order and returns a reproducible
configuration fingerprint. The complete RDKit proposal also carries provider,
inventory, and catalog provenance; an incompatible catalog is rejected.
Parameter containers are snapshotted as finite JSON data and materialized
afresh for each call so one descriptor cannot mutate another descriptor's
configuration.

The six `ProfileType` members are retained compatibility labels, not an
exhaustive taxonomy. `DescriptorFacets` records molecular-information needs,
result semantics/units, methodological tags, typed conditional dependencies,
and scalar/group output structure. `DESCRIPTOR_GROUPS` describes the five VSA
vectors and BCUT2D as ordered groups of existing scalar identities; resolution
does not expand a group. New custom configurations, including diagnostic
selections, that select only part of a group require an explanatory
`selection_rationale`. Historical partial proposals retain their warnings.
Reserved molecular identity and metadata column names are not descriptor
outputs. Facet validation checks concordance with the documented
characterization, not scientific validity.

## Descriptor Calculation Contracts

`DescriptorEngine` resolves a profile once per batch and returns structured
`MoleculeResult` or `BatchResult` objects. Standalone molecule results retain
the complete `ExecutionContext`; batch molecules reference the same context by
hash while the batch serializes it once. Input order, molecule identifiers,
descriptor order, stable output identities, execution policy, catalog and
profile fingerprints, provider versions, declared parameters, and profile
provenance are retained.

The execution policies are explicit:

- `strict` requires an executable profile of supported 1D/2D definitions;
- `diagnostic` permits only the narrowly defined technical candidate path and
  does not change catalog or profile status. A selectable diagnostic profile
  need not have all members technically calculable.

Each `DescriptorResult` has one status:

| Status | Result semantics |
|---|---|
| `calculated` | A finite real scalar, including a legitimate zero. |
| `not_applicable` | A declared molecular or coordinate requirement is unmet. |
| `unavailable` | The implementation or execution policy does not permit invocation. |
| `calculation_error` | Invocation failed or returned an unsupported scalar type. |
| `non_finite` | Invocation returned NaN or infinity; `value` remains `None`. |
| `invalid_molecule` | Parsing, sanitization, type, or atom-count validation failed. |

Non-calculated states always serialize with `value=None`; the engine never
imputes zeros or emits JSON NaN. Per-cell invocation evidence distinguishes
requested policy from whether a callable was actually attempted. Provider
parameter evidence records inspectability, observed defaults, opaque and
non-finite defaults, variadic or extra required parameters, and unresolved
overrides. This evidence is descriptive: observed defaults are not injected.

`BatchResult.canonical_json()` emits sorted strict JSON and
`canonical_sha256` fingerprints those bytes. These hashes establish declared
configuration and serialized-result identity, not callable bytecode,
cross-platform numerical identity, or scientific validity. The workflow
sidecar `source_control` records the local Git HEAD and observed dirty state
only when the adapter belongs to a source checkout at the expected root and
is tracked by Git. This is checkout provenance, not a hash or attestation of
the executing code. Installed distributions, untracked adapter files, missing
Git and failed Git queries report both fields as null; a surrounding unrelated
repository is not used. The input
identity is that of the registry-derived engine inputs, not necessarily the
original CSV. Audit the source/registry correspondence before scientific
use; the inherited preparation step may change identifier tokens or remove
rows. Practical profile and policy examples are in
[Usage](usage.md#explicit-molecular-descriptor-representations).

### Descriptor diagnostic evidence

`analyze_descriptor_diagnostics(engine, molecules, profile)` is the public
in-memory causal-diagnostic entry point. It resolves the explicit profile and
runs one shared `DescriptorEngine` diagnostic batch; the engine result schema
remains 1.2. Registered collectors reuse that batch and may add shared probes,
but they do not create another calculation engine or silently select a profile.
The returned `DescriptorDiagnosticReport` uses report schema 1.0 and ruleset
version 1.0.

The report retains the engine result, cell-linked evidence, charge and BCUT
shared probes, registered-rule metadata, environment, profile and catalog
provenance, coverage, findings, and hashes. `to_dict()` returns a fresh
strict-JSON-compatible document. `canonical_json()` produces compact,
key-sorted UTF-8 JSON with non-ASCII text preserved and rejects `NaN` and
infinities. `canonical_content_sha256` hashes that canonical content excluding
only the report's own hash field. These serialization methods perform no
descriptor calculations and write no files.

Each registered rule evaluation has one of five evidence statuses:
`not_evaluated`, `not_triggered`, `suspected`, `confirmed`, or `unresolved`.
`not_evaluated` means a registered rule could not be applied to that cell under
its prerequisites; it is not the same as an uncovered cell, for which no rule
evaluation exists. `not_triggered` records that an evaluated rule did not
observe its defined anomaly and does not establish scientific approval.
Neither a `calculated` result nor zero findings (including empty input) establishes
scientific approval or absence of anomalies. Inspect coverage for uncovered cells
and registered evaluations recorded as `not_evaluated`.

Rule `D06-CHG-01` replays the four RDKit partial-charge extrema from one ordered
atom-charge probe and compares the selected extrema with the existing scalar
cells, including potentially compromised finite results. Rule `D06-BCUT-01`
covers the eight existing BCUT2D scalar members. A shared ordinary vector probe
is attempted only for a molecule with an accredited, invoked `non_finite`
BCUT2D cell, after checking parser metadata. Accredited invoked finite cells
are `not_triggered` without triggering a probe; failed prerequisites or other
ineligible statuses are `not_evaluated`. The strict Gasteiger contrast
(`nIter=12`, `throwOnParamFailure=True`) is attempted only when the vector
raises a recognized missing-parameter `ValueError`. Confirmation requires
matching exception type, message, and element in both calls; otherwise the
triggered evaluation is `unresolved` as appropriate.
The rules are accredited only to their recorded RDKit 2026.03.2 source
bindings; expected source hashes are provenance references, not proof of
binary identity. The evidence does not create a universal salt or metal policy,
does not confer scientific approval, does not apply a global plus-or-minus 500
filter, and does not define another descriptor profile.

---

## Reference

### Descriptor catalog and profiles

::: hddflyzer.chem.descriptors.DescriptorCatalog

---

::: hddflyzer.chem.descriptors.DescriptorDefinition

---

::: hddflyzer.chem.descriptors.DescriptorFacets

---

::: hddflyzer.chem.descriptors.DescriptorGroup

---

::: hddflyzer.chem.descriptors.inspect_catalog

---

::: hddflyzer.chem.descriptors.inspect_profiles

---

::: hddflyzer.chem.descriptors.DescriptorRequest

---

::: hddflyzer.chem.descriptors.ProfileDefinition

---

::: hddflyzer.chem.descriptors.ResolvedProfile

---

::: hddflyzer.chem.descriptors.resolve_profile

---

### Descriptor engine

The intrinsic CLI and file workflow now adapt registry rows to this same engine;
there is no legacy intrinsic calculation loop. `feature_engineering.run()` and
`calculate_molecular_descriptors()` require an explicit profile. The latter
retains its ordered `dict`/`None` convenience projection, with `None` for any
non-calculated cell or invalid molecule, while the structured engine result
remains authoritative. Reference-dependent feature functions keep their
separate molecule-pair semantics and signatures.

::: hddflyzer.chem.descriptors.ExecutionMode

---

::: hddflyzer.chem.descriptors.DescriptorResultStatus

---

::: hddflyzer.chem.descriptors.DescriptorEngine

---

::: hddflyzer.chem.descriptors.MoleculeInput

---

::: hddflyzer.chem.descriptors.ExecutionContext

---

::: hddflyzer.chem.descriptors.DescriptorResult

---

::: hddflyzer.chem.descriptors.MoleculeResult

---

::: hddflyzer.chem.descriptors.BatchResult

---

::: hddflyzer.chem.descriptors.calculate_molecule

---

::: hddflyzer.chem.descriptors.calculate_batch

---

### Descriptor diagnostic evidence

::: hddflyzer.chem.descriptors.DescriptorDiagnosticReport

---

::: hddflyzer.chem.descriptors.analyze_descriptor_diagnostics

---

### Pipeline

::: hddflyzer.pipeline.PipelineContext

---

::: hddflyzer.pipeline.StageResult

---

::: hddflyzer.pipeline.Stage

---

::: hddflyzer.pipeline.WorkflowExecution

---

::: hddflyzer.pipeline.run_pipeline

---

::: hddflyzer.pipeline.run_workflow

---

::: hddflyzer.pipeline.execute_workflow

---

### Results

::: hddflyzer.results.ResultArtifact

---

::: hddflyzer.results.LoadedArtifact

---

::: hddflyzer.results.classify_artifact

---

::: hddflyzer.results.load_artifact

---

::: hddflyzer.results.WorkflowRun

---

::: hddflyzer.results.load_workflow_run

---

### Science

::: hddflyzer.science.DescriptorSpace

---

::: hddflyzer.science.SimilaritySpace

---

::: hddflyzer.science.ProjectionSpace

---

::: hddflyzer.science.to_descriptor_space

---

::: hddflyzer.science.to_similarity_space

---

::: hddflyzer.science.to_projection_space

---

::: hddflyzer.science.shared_molecule_ids

---

::: hddflyzer.science.has_aligned_molecule_ids

---

::: hddflyzer.science.align_spaces

---

::: hddflyzer.science.SpaceMetricResult

---

::: hddflyzer.science.DescriptorProjectionCorrelationResult

---

::: hddflyzer.science.NeighborhoodPreservationResult

---

::: hddflyzer.science.DescriptorGroupComparisonResult

---

::: hddflyzer.science.similarity_projection_correlation

---

::: hddflyzer.science.similarity_projection_neighbor_overlap

---

::: hddflyzer.science.descriptor_projection_correlations

---

::: hddflyzer.science.projection_neighborhood_preservation

---

::: hddflyzer.science.compare_descriptor_groups

---

### Visualization

::: hddflyzer.viz.inputs.VizInputs

---

::: hddflyzer.viz.inputs.resolve_viz_inputs

---

::: hddflyzer.viz.correlations.plot_hddf_scatters
