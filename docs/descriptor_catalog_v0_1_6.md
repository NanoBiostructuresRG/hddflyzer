# Descriptor catalog increment (v0.1.6 development)

This corrected increment contains 11 untracked text files and 4,451 lines.
It records the Section 4.A–4.B implementation boundary and does not approve a
scientific descriptor matrix or add the unified calculation engine.

## Architecture and impact map

The new code is isolated under `hddflyzer.chem.descriptors`:

| Layer | Module | Responsibility |
|---|---|---|
| Provider discovery | `providers.py` | Read the local `rdkit.Chem.Descriptors.descList` registry and produce a versioned fingerprinted inventory. |
| Descriptor definition | `model.py` | Stable identity, output name, provider/version, callable, family, dimensionality, requirements, parameters, support, validation, scientific status, and pending metadata. |
| Catalog | `catalog.py` | Ordered registration, retrieval, alias resolution, ambiguity rejection, duplicate-ID rejection, and audit findings. |
| Legacy reconciliation | `legacy.py` | Preserve and reconcile all 68 historical output identifiers. |
| Representation profiles | `profiles.py` | Define the six approved profile types and resolve explicit ordered configurations with SHA-256 fingerprints. |
| Calculation engine | Not implemented | Reserved for a later reviewed increment. |

The existing `hddflyzer.chem.feature_engineering` calculation function,
CSV outputs, CLI dispatch, pipeline stages, feature curation, pruning, and
public `hddflyzer.chem` exports are unchanged. This avoids creating a second
calculation path or silently changing current consumers before the reliable
engine/status contract is approved.

## RDKit inventory

The reproducible artifact is
`hddflyzer/chem/descriptors/data/rdkit_descList_2026.03.2.json`.

- RDKit: 2026.03.2.
- Registry scope: `rdkit.Chem.Descriptors.descList` only, not all RDKit.
- Entries: 217.
- Unique names: 217.
- Duplicate names: none.
- Inventory SHA-256: `ccbbbb3cf2aefddb0fbfcf731a770eadd60a9b0e17e72e7b8c0a48bb36b0c308`.

The raw registry is discovery evidence only. It is not automatically copied
into a profile and does not imply implementation validation or scientific
approval.

Discovery, registration, technical availability, implementation validation,
and scientific approval are separate states. The curated catalog preserves
68 historical IDs and currently exposes 49 RDKit callables (including QED).
Forty-nine of the 217 raw registry names are represented by a catalog ID or
alias; the other 168, including `ExactMolWt` and `MaxEStateIndex`, remain raw
discoveries and are not registered in this increment.

The archived 2026.03.2 inventory and reconciliation artifacts retain their
original canonical fingerprints. Their internal integrity can be checked on
any runtime, but live reconciliation accepts a supplied inventory only when
both its RDKit version and registry fingerprint match the installed runtime.
This prevents historical metadata from being joined to callables from a
different RDKit version.

## Reconciliation of the 68 historical identifiers

The complete row-level artifact is
`hddflyzer/chem/descriptors/data/legacy_68_reconciliation_2026.03.2.json`.
Its reconciliation SHA-256 is
`b5b8c77565b0348dbc5fc67fdc765a9c1d16d804ddd33c53479cb9d38b444223`.

| Resolution | Count | Interpretation |
|---|---:|---|
| Exact local `descList` name | 44 | Callable exists under the historical name. |
| Historical alias to local `descList` name | 5 | `MW → MolWt`, `Chi2 → Chi2n`, `Chi3 → Chi3n`, `Chi4 → Chi4n`, and `QED → qed`; output identity is preserved. |
| RDKit 3D callable outside `descList`, deferred | 5 | PMI1–3 and NPR1–2 require a conformer contract and are not executable here. |
| Existing HDDFlyzer derived formula, pending | 6 | Formula semantics, dimensionality/convention, domain, and engine registration require review. |
| Existing HDDFlyzer index candidate, pending | 4 | LeadLikeness, Pharma_Complexity, Synthetic_Accessibility, and Desirability_Profile remain unvalidated candidates. |
| Unsupported historical call | 4 | EccentricConnectivityIndex, Zagreb1, Zagreb2, and Platt are retained but cannot be requested as executable. |

QED is recorded with provider RDKit and family `drug_likeness`; it is not
classified as an HDDFlyzer-specific index. Missing definitions,
units/conventions, and domain evidence are explicitly pending rather than
inferred from names or the raw RDKit registry.

## Profile definitions

Profiles select catalog identities; providers remain descriptor attributes.
A descriptor can therefore belong to multiple profiles without duplicating
its identity or callable.

| Profile | Members | State in this increment |
|---|---:|---|
| RDKit 1D/2D (`rdkit_2d`) | 48 | Explicit ordered proposal based on the prior 48-candidate review; not a claim that all 217 raw entries are approved. |
| Physicochemical (`physicochemical`) | 24 | Explicit provider-independent proposal; descriptor-specific scientific justification remains pending. |
| Topological (`topological`) | 21 | Explicit molecular-graph proposal; excludes the four failed historical calls. |
| 3D (`3d`) | 5 | Deferred and non-executable; no conformer generation. |
| HDDF (`hddf`) | 4 | Pending and non-executable; existing candidates only, excluding RDKit QED. |
| Custom (`custom`) | Configurable | Ordered investigator selection with unknown, ambiguous, duplicate, parameter, availability, and requirement checks. |

Resolved profiles preserve order and carry a SHA-256 configuration
fingerprint over profile identity/version/status, descriptor identity,
provider/version, implementation metadata, and parameters. Proposed,
pending, and deferred profiles can be inspected structurally but cannot be
requested as executable configurations.

The physicochemical and topological proposals are both subsets of the
48-member RDKit 1D/2D proposal. They do not overlap each other in the current
lists, but this is not an exclusivity rule: profiles may overlap and reuse one
catalog definition. Within one resolved profile, distinct IDs may not produce
the same output name because that would create an ambiguous matrix schema.

The configuration fingerprint is not a hash of callable bytecode. It records
the declared implementation reference, provider version, definition version,
profile order, and immutable finite-JSON parameters. A callable change must
therefore be accompanied by an updated declared implementation identity or
version. Arbitrary code inspection is intentionally not performed.

## Corrective review R01–R06

| Finding | Correction |
|---|---|
| R01 | Archival integrity and live discovery are tested separately; version or registry mismatches are rejected before reconciliation. |
| R02 | The default historical catalog is selected only when the catalog argument is `None`; an explicitly empty catalog remains empty. |
| R03 | The empty custom template remains inspectable and non-executable; an executable configuration with no members is rejected. |
| R04 | Resolution rejects output-name collisions among different selected IDs while preserving overlap between separate profiles. |
| R05 | Every request path validates unique parameter names, known parameters, finite JSON values, and supported JSON types; mutable inputs and profile member collections are defensively snapshotted. |
| R06 | RDKit registry names are grouped before lookup creation; duplicate, missing, and non-callable expected entries preserve their historical ID as explicitly unavailable/unsupported definitions. |

Technical executability remains separate from scientific approval. A custom
configuration can be technically executable with a callable whose scientific
status is still `not_reviewed`.

## Known limitations

- The historical engine still substitutes some errors with zero; this
  increment catalogs the problem but does not fix or integrate the engine.
- No descriptor has been newly scientifically validated by registry discovery.
- Definitions, units/conventions, domains, and descriptor-specific profile
  justifications without independent evidence remain explicitly pending.
- The proposed lists are reviewable configurations, not frozen CNR1–Ki
  representations.
- No CNR1–Ki structures were read or calculated.
- No CLI, CSV, manifest, curation, pruning, conformer, selection, resampling,
  dependency, or package-version behavior was changed.
