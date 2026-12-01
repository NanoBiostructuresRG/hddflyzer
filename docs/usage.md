# Usage

This page shows how to run HDDFlyzer from the command line and how to interpret
the result folder it creates.

## Installation

To install the published package (which may differ from this development
branch):

```bash
pip install hddflyzer
```

> Python 3.11 or newer is required. RDKit is best installed from conda-forge
> before installing HDDFlyzer.

```bash
conda create -n hddflyzer_env python=3.11
conda activate hddflyzer_env
conda install -c conda-forge rdkit
pip install hddflyzer
```

For the development version described here, install from a source checkout
with `pip install -e .`. UMAP support uses `umap-learn`, listed in the
package dependencies.

## Quick Start

Prepare a molecule registry, inspect the available configurations, and run an
explicit intrinsic representation for the `aocd` collection:

```bash
hddflyzer data prepare aocd
hddflyzer chem descriptors profiles
hddflyzer chem features aocd --profile-file path/to/profile.json
```

Supply the custom JSON file described below, and audit the registry against
the source CSV after preparation before proceeding to scientific use.

The `aocd` value is the dataset tag. HDDFlyzer uses that tag to locate input
data and to write outputs under `results/aocd/`.

## Input Data

HDDFlyzer starts from a local molecular collection stored as a CSV file. By
default, input collections are placed in:

```text
examples/
```

For a tag named `aocd`, a typical input file is:

```text
examples/valid_metadata_aocd.csv
```

When you run:

```bash
hddflyzer data prepare aocd
```

HDDFlyzer searches the input directory for a CSV file whose filename contains
the tag `aocd`. You can also pass an explicit CSV path:

```bash
hddflyzer data prepare aocd path/to/input.csv
```

The input table must contain a SMILES column. Columns whose names contain
`smiles` or `canonical_smiles` are detected automatically. A compound identifier
column is optional; HDDFlyzer detects `identifier`, `id`, `compound_id`, or
`molecule_id` when present, and otherwise creates identifiers automatically.

!!! warning "Source identity must be audited"
    The inherited `data.prepare` step may infer numeric or missing identifiers
    (for example, `001` or `NA`) and drop duplicate identifiers. The intrinsic
    workflow preserves the strings in the registry it receives; it cannot
    recover identifiers or rows lost during preparation. Before scientific
    use, independently reconcile source and registry identifiers, molecular
    structures, row counts, and all exclusions. An unaudited registry is not
    an accredited molecular population. This audit is not automatically
    enforced by the current software.

To use a different input directory, set `HDDFLYZER_DATA_DIR`:

```powershell
$env:HDDFLYZER_DATA_DIR = "C:\path\to\csvs"
hddflyzer data prepare aocd
```

```bash
HDDFLYZER_DATA_DIR=/path/to/csvs hddflyzer data prepare aocd
```

## Running the Workflow

The canonical workflow follows this shape:

```text
compound collection
  -> registry
  -> descriptors and similarity
  -> dimensionality reduction
  -> visualization
  -> manifest/results
```

Intrinsic feature calculation always requires an explicit configuration. A
small compatible pipeline plan can use the same custom configuration file:

```bash
hddflyzer pipeline run aocd --stages chem.features --profile-file path/to/profile.json
```

The historical full stage sequence is not a universal default representation:
fixed BASE or HDDF stages may require columns absent from a custom profile.
HDDFlyzer rejects known column incompatibilities before execution and
preserves explicit stage order. Empty plans, duplicate names, and inversions
of known dependencies are rejected. Omitted stages are not inserted.
Unrelated stage plans do not accept descriptor selection:

```bash
hddflyzer pipeline run aocd --stages data.prepare
```

A pruning plan requires a compatible verified matrix and current BASE
statistics. The required producer order is `chem.features` →
`chem.stats.base` → `chem.pruning`. The historical BASE configuration
requires 56 columns, including unsupported and deferred 3D descriptors.
No current strict profile satisfies that contract; this is a dependency
description, not a runnable strict plan. Existing verified inputs may
satisfy omitted prerequisites, but their presence alone is not evidence
of validity. The pipeline reports invalid configurations with a
nonzero CLI exit status; the Python API raises `ValueError` for invalid plans.

## Understanding the Result Folder

All workflow outputs are written under:

```text
results/<tag>/
```

For `aocd`, this becomes:

```text
results/aocd/
```

The preparation step creates the canonical molecule registry:

```text
results/aocd/registry/molecules.csv
```

This registry records identifiers, raw and canonical SMILES, validity
flags, source provenance, and source-row indices, subject to the
preparation limitation above. Downstream descriptor,
similarity, dimensionality-reduction, and visualization steps use this registry
as the shared molecule base.

Important result files include:

- `manifest.json`
- `workflow_summary.md`
- registry, chemistry, feature, dimensionality-reduction, and figure outputs
- operation metadata

Representative outputs include:

- canonical molecule registry;
- descriptor tables;
- Tanimoto similarity matrix;
- PCA, t-SNE, and UMAP projection coordinates;
- figures;
- result manifest and workflow summary.

## Workflow Modules

<div class="hdf-grid hdf-grid--three">
  <article class="hdf-card hdf-card--compact">
    <h3>Data</h3>
    <p><code>hddflyzer data prepare</code> builds the canonical molecule registry from a local collection.</p>
  </article>

  <article class="hdf-card hdf-card--compact">
    <h3>Chemistry</h3>
    <p><code>hddflyzer chem</code> computes descriptors, Tanimoto similarity, and feature pruning.</p>
  </article>

  <article class="hdf-card hdf-card--compact">
    <h3>Dim. reduction &amp; viz</h3>
    <p><code>hddflyzer dimred</code> and <code>hddflyzer viz</code> run PCA, t-SNE, UMAP, and generate figures.</p>
  </article>
</div>

<table class="hdf-pipeline-table">
  <thead>
    <tr>
      <th>Module</th>
      <th>Subcommand</th>
      <th>Description</th>
      <th>Output category</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>data</code></td>
      <td><code>prepare</code></td>
      <td>Build canonical molecule registry</td>
      <td><code>registry</code></td>
    </tr>
    <tr>
      <td><code>chem</code></td>
      <td><code>features</code></td>
      <td>Compute molecular descriptors</td>
      <td><code>chem</code></td>
    </tr>
    <tr>
      <td><code>chem</code></td>
      <td><code>tanimoto</code></td>
      <td>Compute Tanimoto similarity matrix</td>
      <td><code>chem</code></td>
    </tr>
    <tr>
      <td><code>chem</code></td>
      <td><code>pruning</code></td>
      <td>Prune low-variance and correlated features</td>
      <td><code>chem</code></td>
    </tr>
    <tr>
      <td><code>dimred</code></td>
      <td><code>pca</code></td>
      <td>PCA projection</td>
      <td><code>dimred</code></td>
    </tr>
    <tr>
      <td><code>dimred</code></td>
      <td><code>tsne</code></td>
      <td>t-SNE projection</td>
      <td><code>dimred</code></td>
    </tr>
    <tr>
      <td><code>dimred</code></td>
      <td><code>umap</code></td>
      <td>UMAP projection</td>
      <td><code>dimred</code></td>
    </tr>
    <tr>
      <td><code>viz</code></td>
      <td><code>pca analysis</code></td>
      <td>Generate PCA figures</td>
      <td><code>figures</code></td>
    </tr>
  </tbody>
</table>

## Common CLI Commands

```bash
# Data preparation
hddflyzer data prepare aocd
hddflyzer data prepare aocd path/to/input.csv

# Pipeline control
hddflyzer pipeline run aocd --stages data.prepare
hddflyzer pipeline run aocd --stages chem.features --profile-file path/to/profile.json

# Module-level commands
hddflyzer chem tanimoto aocd
hddflyzer chem descriptors catalog
hddflyzer chem descriptors profiles
hddflyzer chem features aocd --profile-file path/to/profile.json
hddflyzer chem features aocd --profile rdkit_2d_complete_registry --diagnostic
```

The following are conditional command references, not additional steps for
the two-column demonstration. BASE statistics require all configured BASE
columns, including unavailable or deferred descriptors. Historical HDDF statistics require all HDDF columns; PCA requires
`QED`, `Desirability_Profile`, and at least two BASE and two HDDF columns.
The pending HDDF scores are not enabled by strict execution, so the historical
full sequence is not currently an executable strict workflow. Feature-mode
t-SNE and UMAP require at least two recognized descriptor columns and reject
unclassified descriptors. All projections remain subject to sample size,
variance, and other data-dependent requirements.

```bash
hddflyzer chem stats base aocd
hddflyzer chem pruning aocd
hddflyzer dimred pca aocd
hddflyzer viz pca analysis aocd
```

## Explicit Molecular Descriptor Representations

HDDFlyzer uses one catalog, one deterministic resolver, and one calculation
engine from the in-memory API through the CLI and pipeline. There is no implicit
descriptor representation. The historical `rdkit_2d`, `physicochemical`,
`topological`, `3d`, `hddf`, and `custom` profile types remain compatibility
labels; they are not a closed scientific taxonomy. The built-in configurations
are proposed, pending, or deferred and therefore are not ordinary strict
defaults.

Catalog definitions carry orthogonal, read-only scientific facets: molecular
information requirements, result semantics and units, methodological bases,
typed dependencies, and scalar/group structure. Five VSA vectors and BCUT2D
are represented as ordered groups of the existing 65 scalar identities. Group
metadata never creates a second descriptor or expands a selection. A new
custom configuration selecting only part of a group must record a nonempty
`selection_rationale`; historical partial proposals instead expose a warning.

Inspect the live catalog and concrete configurations without calculating:

```bash
hddflyzer chem descriptors catalog
hddflyzer chem descriptors profiles
```

### Custom configuration file

Normal strict CLI execution uses a versioned inert JSON configuration supplied
by the investigator. For example, save this temporary file as `profile.json`:

```json
{
  "schema_version": "1.0",
  "identifier": "mw-rings-example",
  "version": "1",
  "profile_type": "custom",
  "status": "executable",
  "description": "Technical two-column demonstration.",
  "descriptors": ["MW", "RingCount"]
}
```

Then run:

```bash
hddflyzer chem features aocd --profile-file profile.json
hddflyzer chem features aocd --profile-file profile.json --save-pkl
```

Descriptor entries may instead be objects with `reference`, `parameters`, and
`rationale`. The loader rejects unknown fields or schema versions, duplicate
JSON keys, empty selections, alias-equivalent duplicates, invalid overrides,
reserved output names, unsupported requirements, and non-finite JSON. An
`executable` request means only that strict technical execution is requested;
it does not confer numerical validation, scientific approval, or study
suitability.

Strict mode is the execution default. It publishes
`results/<tag>/features/full/features.csv` only when all selected identities
are valid and all selected cells are finite calculated values. Registry rows
marked ineligible are excluded from the full eligible population and recorded
in the input audit; a sample explicitly requesting an ineligible row is
rejected. The first two columns are the
exact engine SMILES field and string-preserved `identifier`; remaining columns
follow resolved profile order. `descriptor_results.json` retains the complete
schema 1.2 engine result, while `features_metadata.json` and
`descriptor_attempt_status.json` bind the matrix to its input, profile, engine,
catalog, characterization, files, versions, and available source-control
metadata. Optional pickle output is only a cache. Once an accepted strict
request starts, its attempt marker is made non-current before registry access
or calculation. A matrix becomes current only after successful
publication. Invalid configuration requests and diagnostics do not invalidate
a previous matrix; if writing the initial marker fails, calculation is not
started. Incomplete calculated batches are retained below
`features/full/failed/`; earlier input or publication errors may leave only
an attempt marker. Normal intrinsic matrix readers reject non-current matrices
and verify the documents and CSV cells against the recorded engine result.
A trusted pickle read also verifies its cells.

Strict normal publication has an additional charge-diagnostic condition when
the resolved profile selects any of `MinPartialCharge`, `MaxPartialCharge`,
`MinAbsPartialCharge`, or `MaxAbsPartialCharge`. Every selected charge cell must
have exactly one linked `D06-CHG-01` evaluation with status `not_triggered`, and
the shared molecule probe must provide complete, ordered, finite atom charges.
All four recorded replayed extrema must agree with those atom charges; only
the extrema selected in the profile are compared with the original scalar
cells. Missing,
unresolved, suspected, confirmed, malformed, unlinked, non-finite, or
contradictory evidence blocks publication; no numeric cutoff is substituted for
this causal check. Passing evidence is embedded as `strict_charge_gate` in
`descriptor_results.json`. A blocked attempt is marked `failed_diagnostic_gate`,
its evidence is segregated below `features/full/failed/`, and any older normal
matrix remains on disk but is stale and non-current. Canonical readers reject
older strict matrices selecting these charge descriptors if the required gate
evidence is absent; regenerate those matrices. `allow_legacy=True` cannot bypass
the gate or strict-attempt state. Profiles without these charge descriptors
and the explicit CLI `--diagnostic` path retain their existing behavior. Direct
engine calls and raw or pre-contract legacy reads outside the canonical strict
reader are not covered by this guarantee.

Diagnostic execution must also select a profile explicitly:

```bash
hddflyzer chem features aocd \
  --profile rdkit_2d_complete_registry --diagnostic
```

Diagnostic artifacts are stored below `features/full/diagnostic/`, never
published as the normal matrix, and excluded from normal descriptor-table
selection and the current manifest inventory. Successfully written
diagnostic evidence is retained separately for each attempt. Diagnostic success means that evidence was recorded; it does not
imply complete cells or status promotion. The `diagnostic_selectable` field
indicates whether a configuration can be selected for diagnostic inspection,
not that every member can be calculated.

The current BASE/HDDF statistics, pruning selection, and pruning-mode t-SNE
and UMAP products carry provenance of their verified matrix and relevant
parent products. Stale products remain on disk but are excluded when the current inventory
is rebuilt and rejected by their semantic loaders. Regenerate older
products without the required provenance. This does not certify all figures,
projections, external files, or generic file reads. An already loaded table
is a snapshot, not a continuously validated live view. Explicit legacy reads
(`allow_legacy=True` where supported) are unverified and do not override a
strict attempt marker or the strict charge publication contract. Hashes provide consistency checks, not authentication
of untrusted files. Changes to the source CSV or registry outside a new
calculation are not automatically detected by these checks.

The public diagnostic API can evaluate causal evidence for an explicitly
selected profile without writing files:

```python
from pathlib import Path

from hddflyzer.chem.descriptors import (
    DescriptorEngine,
    ExecutionMode,
    MoleculeInput,
    ProfileStatus,
    analyze_descriptor_diagnostics,
    build_full_catalog,
    make_custom_profile,
)

profile = make_custom_profile(
    [
        "MinPartialCharge",
        "MaxPartialCharge",
        "MinAbsPartialCharge",
        "MaxAbsPartialCharge",
    ],
    identifier="charge-diagnostic-example",
    version="1",
    status=ProfileStatus.EXECUTABLE,
)
report = analyze_descriptor_diagnostics(
    DescriptorEngine(build_full_catalog()),
    [
        MoleculeInput("ethanol", "CCO"),
        MoleculeInput("iron-mixture", "C[Fe]C.CCO"),
    ],
    profile,
)
assert report.batch.execution_mode is ExecutionMode.DIAGNOSTIC
coverage = report.to_dict()["coverage"]
findings = report.to_dict()["findings"]

# Serialization is in memory; the caller chooses any external destination.
destination = Path("/user/chosen/output/descriptor_diagnostics.json")
destination.write_text(report.canonical_json(), encoding="utf-8")
```

Inspect `coverage` to distinguish evaluated from uncovered cells and
`findings` for `suspected`, `confirmed`, or `unresolved` evaluations. Zero
findings, including for empty input, do not demonstrate absence of anomalies:
inspect coverage, including uncovered and `not_evaluated` cells. The API
runs one diagnostic engine batch and returns evidence; it is distinct from the
CLI diagnostic artifact workflow and from the fixed historical Increment 03
report. The example intentionally leaves destination ownership and writing to
the caller.

Aliases resolve to stable identities: `MolWt` selects historical output `MW`.
Molecule identifiers must be nonempty and unique. SMILES is one explicit field;
trailing payloads and malformed inputs are rejected rather than truncated. The
engine preserves stereochemistry, charge, and disconnected fragments and does
not desalt, neutralize, tautomerize, or generate conformers. Every cell is
`calculated`, `not_applicable`, `unavailable`, `calculation_error`,
`non_finite`, or `invalid_molecule`; missing and failed cells are never replaced
with zero.

!!! warning "Scientific interpretation"
    Registration, technical availability, successful execution, and scientific
    approval are independent. Candidate definitions retain documented unit,
    parameter, coordinate, and validation limitations. Cross-version numerical
    reproducibility is not claimed.

## Current Scope and Boundaries

HDDFlyzer is not currently:

- a docking workflow;
- a web dashboard;
- a cloud or server workflow;
- an automatic clustering system;
- an enrichment workflow;
- an automatic chemical interpretation engine;
- a conformer-generation or three-dimensional descriptor workflow;
- an automatic choice of a scientific descriptor representation.

## Safety Notes

!!! warning "Security defaults"
    - Pickle loading is **blocked by default** in all public loaders. Use
      `allow_pickle=True` only with trusted local files.
    - The strict descriptor workflow, result reconstruction and manifest
      writer reject empty or path-like tags. Inherited entry points can
      sanitize tags before validation. Use trusted, simple dataset tags.
    - Reconstructed artifacts must remain inside `results/<tag>/`.
    - `update_manifest()` rejects files outside the run directory.
