# Unified descriptor engine (v0.1.6 Increment 03)

## Scope and architecture

`hddflyzer.chem.descriptors.engine` is the reusable in-memory calculation
layer between resolved representation profiles and future matrix-producing
workflows. It is one engine for all six approved profile types; profiles remain
ordered selection configurations, providers remain descriptor metadata, and
the catalog remains the only source of implementations.

The engine does not use descriptor-name conditionals. It resolves a profile
once per batch and calls each resolved `DescriptorDefinition.calculator` with
the resolved parameters. Consequently, registering a supported scalar callable
is sufficient for the loop to use it. Every invocation receives a fresh RDKit
molecule copy and fresh ordinary parameter containers, preventing one
descriptor from mutating another descriptor's input or configuration.

This increment is not connected to the existing CLI, CSV calculation path,
pipeline, feature curation, or feature pruning. The legacy calculation function
therefore retains its old behavior until a separately reviewed integration
increment. No CNR1–Ki data are used here.

## Python interfaces

The primary objects are:

- `DescriptorEngine(catalog)`: reusable engine bound to one catalog.
- `MoleculeInput(identifier, smiles)`: explicit batch input identity.
- `calculate_molecule(...)` / `DescriptorEngine.calculate_molecule(...)`:
  returns one `MoleculeResult`.
- `calculate_batch(...)` / `DescriptorEngine.calculate_batch(...)`: resolves
  once and returns a `BatchResult` containing ordered molecule and descriptor
  results.
- `ExecutionMode.STRICT` and `ExecutionMode.DIAGNOSTIC`: explicit policies;
  there is no implicit fallback between them.
- `ExecutionContext`: the immutable requested policy, parsing/environment
  contract, catalog identity, resolved profile identity/provenance, and ordered
  descriptor configuration shared by every result from one calculation.

Strict execution requires an `EXECUTABLE` `ProfileDefinition` and calls
`resolve_profile(..., require_executable=True)` internally. Pre-resolved
profiles are rejected so callers cannot bypass that gate. It invokes only
definitions whose dimensionality is explicitly `1d_2d`; `unknown`, `derived`,
and `3d` definitions are rejected during resolution, before any callable is
invoked. For example:

```python
from hddflyzer.chem.descriptors import (
    DescriptorEngine,
    DescriptorRequest,
    ProfileDefinition,
    ProfileStatus,
    ProfileType,
    build_full_catalog,
)

catalog = build_full_catalog()
profile = ProfileDefinition(
    identifier="reviewed-runtime-example",
    profile_type=ProfileType.CUSTOM,
    version="1",
    status=ProfileStatus.EXECUTABLE,
    members=(DescriptorRequest.create("MW"), DescriptorRequest.create("RingCount")),
    description="Technical example only; not a scientific profile approval.",
)
result = DescriptorEngine(catalog).calculate_molecule(
    "ethanol", "CCO", profile
)
```

Diagnostic execution is explicit and is intended for technical evidence. It
can invoke a supported `1d_2d` definition, or an available RDKit candidate
whose dimensionality is `unknown` only when its catalog metadata explicitly
records the pending coordinate-requirement review. This narrow candidate path
uses the registered fixed parameter overrides on a sanitized, conformer-free
molecule. The catalog support, implementation-validation, scientific, and
profile states are not changed. Non-RDKit candidates, missing implementations,
deferred/unsupported definitions, unmet requirements, supported `unknown` or
`derived` definitions, and all known 3D/conformer-dependent definitions remain
non-executed.

```python
from hddflyzer.chem.descriptors import (
    DescriptorEngine,
    ExecutionMode,
    MoleculeInput,
    build_complete_rdkit_profile,
    build_full_catalog_reconciliation,
)

reconciliation = build_full_catalog_reconciliation()
profile = build_complete_rdkit_profile(reconciliation.inventory)
batch = DescriptorEngine(reconciliation.catalog).calculate_batch(
    (MoleculeInput("ethanol", "CCO"),),
    profile,
    mode=ExecutionMode.DIAGNOSTIC,
)
```

## Molecular identity and parsing

Inputs require an explicit non-empty string identifier and a raw SMILES value.
Duplicate identifiers are rejected before calculation; identical structures
with different identifiers remain distinct rows. A SMILES must be one string
field and must not be blank. Only surrounding ASCII U+0020 spaces are accepted
and removed for parsing; the exact raw input is retained in the result. Names
or other trailing fields (for example, `CCO ethanol`), line breaks, tabs, and
other control characters are rejected before RDKit is called, so input is
never silently truncated to a first token or first line.

Before calling RDKit, HDDFlyzer accepts exactly one of these field shapes:

- one SMILES token containing no whitespace and no literal `|`; or
- one SMILES token, one or more ASCII U+0020 separator spaces, and exactly one
  extension delimited by a single opening and closing `|`.

Consequently, the trimmed field must contain exactly zero or two literal
vertical bars. The closing delimiter must be the last non-surrounding-space
character. Trailing payloads, molecule names, repeated extensions, unmatched
delimiters, and whitespace inside the SMILES token are rejected. CXSMILES
content may contain its defined internal spaces and entity-escaped label
characters such as `&#59;` or `&#124;`. This is the bounded HDDFlyzer input
contract, not a general validator for the complete CXSMILES specification;
chemical interpretation remains delegated to RDKit.

RDKit `MolFromSmiles` runs with sanitization enabled, `parseName=False`, and
`allowCXSMILES=True`. The engine records canonical isomeric SMILES, atom count,
fragment count, and formal charge for a valid input.

The raw string is preserved, and any embedded conformer is removed before a
scalar callable is invoked. There is no desalting, neutralization,
tautomerization, stereochemistry removal, conformer generation, or other
standardization. Charges, disconnected fragments, and stereochemistry therefore
remain part of the calculated molecular representation. RDKit parser messages
are not suppressed by changing global `RDLogger` state. Ordinary descriptor
`Exception` instances are captured per cell; `BaseException` subclasses such as
process interrupts are not swallowed.

## Result states and precedence

Every molecule has the full ordered descriptor schema, including invalid
inputs and failed calculations. A cell has exactly one state:

| State | Meaning |
|---|---|
| `calculated` | A finite accepted real numeric scalar, including an observed numeric zero. This is a runtime state, not scientific validation. |
| `not_applicable` | A known molecular/domain prerequisite is unmet, including a conformer requirement. |
| `unavailable` | The implementation is missing, deferred, unsupported, or blocked by diagnostic policy. |
| `calculation_error` | The callable raised an ordinary exception or returned an invalid scalar type. |
| `non_finite` | The callable returned NaN, positive/negative infinity, or a non-finite conversion. |
| `invalid_molecule` | The molecular input type, text, parse, sanitization, or atom count is invalid. |

Precedence is deterministic: invalid molecular input is applied to every cell
first; implementation/support and prerequisites are evaluated next; invocation
and numeric validation follow. Python and NumPy integer/floating scalars are
accepted, except booleans. Integers retain arbitrary precision. Strings,
`None`, complex values, lists, and arrays are errors. A non-calculated cell has
`value=null`; the engine never substitutes zero, a sentinel, or serialized NaN.

Each `DescriptorResult` records the stable descriptor/output identity,
provider and version, definition version, implementation reference, registered
parameter overrides, all four independent catalog states, pending metadata,
result state/reason, optional error evidence, and value. Provider signature
evidence is recorded separately: observed finite serializable defaults,
explicit classifications for NaN and positive/negative infinity defaults,
opaque defaults, extra required parameters, variadic parameters,
inspectability, signature-inspection exception type, and any required
parameters unresolved by registered overrides. These fields are strict-JSON
evidence only; the engine does not inject observed defaults or invent values.
An ordinary failure while collecting signature evidence is recorded as an
uninspectable contract and cannot block an otherwise authorized invocation.
Per-cell `invocation.attempted` and `invocation.mode` describe what actually
happened and are separate from the requested execution policy. Molecule and
batch summaries count every cell state and observed calculated zeros.

## Reproducibility and diagnostic evidence

Engine result schema `1.1` added the immutable `execution_context`, its canonical
hash, per-cell invocation evidence, and provider parameter evidence. Schema
`1.2` adds JSON-safe `non_finite_defaults` classifications and
`introspection_error_type` to that evidence and records the stricter input-field
grammar in the parsing policy. A
standalone `MoleculeResult.to_dict()` embeds that complete context even for an
invalid molecule or a policy-blocked descriptor. Within a serialized batch,
each molecule links to the same context by hash while the batch embeds it once;
both representations therefore preserve the requested strict/diagnostic mode.

`BatchResult.to_dict()` includes the engine schema version, Python/RDKit/package
and provider versions, parsing policy, catalog definition count and canonical
fingerprint, actual profile ID/version/type/status/fingerprint/provenance,
ordered descriptor IDs/outputs/parameter overrides and provider evidence, all
molecule identities, and summary counts. `canonical_json()` uses sorted compact UTF-8 JSON with
`allow_nan=False`; `canonical_sha256` hashes those canonical bytes. It does not
claim callable-bytecode or cross-platform numerical identity.

The fixed panel and report builder live in
`hddflyzer.chem.descriptors.diagnostics`. Regenerate the checked development
evidence from the repository root in the designated environment:

```text
conda run -n hddflyzer_env python tools/generate_increment03_diagnostic.py
```

The generated file is
`tests/data/descriptor_engine_diagnostic_2026.03.2.json`. It records the checked
out source commit separately from all working-tree paths, so uncommitted code is
not attributed solely to the base commit. Its canonical content hash excludes
only its own `canonical_content_sha256` field; this differs from its file-byte
hash and does not attest callable bytecode. No timestamp enters the canonical
payload.

In RDKit 2026.03.2 the complete 217-member candidate profile over eight inputs
produces 1,736 cells: 1,511 finite calculations, 8 non-finite BCUT2D outcomes
for sodium acetate, and 217 invalid-molecule cells for `C1CC`. There are 1,033
observed calculated numeric zeros; that count is runtime evidence and does not
individually establish their scientific meaning. The separate 19 historical non-registry records
produce 5 `not_applicable` 3D cells and 14 `unavailable` cells on the execution
probe; none is invoked.

## Limitations

- Diagnostic calculation establishes runtime behavior, not numerical accuracy,
  domain validity, scientific approval, or suitability for a study.
- The 168 newly registered RDKit definitions retain candidate status and their
  pending coordinate/parameter/scientific metadata.
- Provider-returned finite sentinels cannot be distinguished from meaningful
  values without descriptor-specific scientific validation.
- Python signature introspection cannot recover defaults hidden by opaque or
  uninspectable callables; those contracts remain explicitly unresolved, and
  no default is injected into an invocation.
- No conformers or 3D values are generated, and historical unsupported
  topological, derived, and HDDF implementations remain unrepaired.
- The in-memory result is not yet an ML matrix and is not integrated into any
  CLI, CSV, manifest, pipeline, curation, or pruning workflow.
- Numerical reproducibility across RDKit versions or platforms is not claimed.
