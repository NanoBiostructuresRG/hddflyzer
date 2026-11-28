# Descriptor catalog increment (v0.1.6 development)

This development report covers the accepted historical catalog and the
Increment 02 complete-RDKit expansion, including corrective findings R07–R09.
It records the catalog/profile boundary and does not approve a scientific
descriptor matrix or add the unified calculation engine.

## Architecture and impact map

The new code is isolated under `hddflyzer.chem.descriptors`:

| Layer | Module | Responsibility |
|---|---|---|
| Provider discovery | `providers.py` | Read the local `rdkit.Chem.Descriptors.descList` registry and produce a versioned fingerprinted inventory. |
| Descriptor definition | `model.py` | Stable identity, output name, provider/version, callable, family, dimensionality, requirements, parameters, support, validation, scientific status, and pending metadata. |
| Catalog | `catalog.py` | Ordered registration, retrieval, alias resolution, ambiguity rejection, duplicate-ID rejection, and audit findings. |
| Legacy reconciliation | `legacy.py` | Preserve and reconcile all 68 historical output identifiers. |
| Full catalog | `full_catalog.py` | Reuse historical identities, register remaining live RDKit names, bind callable provenance, and export deterministic evidence. |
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

The raw registry is discovery evidence only. It is not a default or approved
profile; the separately constructed complete-registry proposal remains
non-executable and does not imply implementation validation or scientific
approval.

Discovery, registration, technical availability, implementation validation,
and scientific approval are separate states. The expanded catalog preserves
68 historical IDs, reuses 49 of them for live RDKit registry names, and adds
168 candidate definitions, including `ExactMolWt` and `MaxEStateIndex`. With
19 historical definitions outside `descList`, the designated catalog contains
236 definitions: 217 registry-backed and 19 additional historical records.

All 217 live registry entries are callable in the designated environment.
Only the 49 inherited definitions are currently marked technically supported;
the 168 additions remain candidates because definition, unit/convention,
domain, coordinate requirements, and parameter contract are unresolved. A
callable being registered and structurally verified is not numerical
validation or scientific approval.

The archived 2026.03.2 inventory and reconciliation artifacts retain their
original canonical fingerprints. Their internal integrity can be checked on
any runtime, but live reconciliation accepts a supplied inventory only when
both its RDKit version and registry fingerprint match the installed runtime.
This prevents historical metadata from being joined to callables from a
different RDKit version.

The row-level expansion artifact is
`hddflyzer/chem/descriptors/data/rdkit_full_catalog_expansion_2026.03.2.json`.
It uses schema 1.1 and maps every live registry name to one stable catalog ID,
including the five historical aliases. Its hashes are:

- Canonical content SHA-256: `64d0833c752d83e66eaab7ba52a0e819d7c6a7385412122170efca31ffce3875`.
- Catalog canonical SHA-256: `00f2a125e14ad1403cdd59890cb5cd5e5d7b9e841c327974b541b55647080f26`.
- JSON file-byte SHA-256: `e5b6942f33c6b466e05cff745402e935ae79de313922bb0a1f78267275bea413`.

The canonical-content hash covers sorted compact JSON without its own hash
field. The catalog hash covers ordered declared definition metadata. The file
hash covers the emitted bytes. None is a callable-bytecode attestation.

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

The separately identified `rdkit_2d_complete_registry` configuration is not a
seventh profile type and does not replace the historical `rdkit_2d` proposal.
For RDKit 2026.03.2 it contains 217 ordered references, has version
`2026.03.2-registry-proposal.1`, and remains `PROPOSED` and non-executable.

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

The complete-registry configuration additionally carries an explicit
`ProfileProvenance` contract: provider/version, inventory fingerprint, registry
name count, catalog fingerprint, and catalog definition count. Resolution
rejects a different declared provider version or catalog identity, including
same-version registry membership drift. The caller must explicitly rebuild the
complete configuration from the current live inventory. Historical and custom
profiles have no provenance binding and retain their original behavior.

## Python inspection examples

Inspect the complete non-executable proposal with its bound provenance:

```python
from hddflyzer.chem.descriptors import (
    build_complete_rdkit_profile,
    build_full_catalog,
    resolve_profile,
)

catalog = build_full_catalog()
profile = build_complete_rdkit_profile()
resolved = resolve_profile(profile, catalog)
print(profile.provenance.to_dict())
print(len(resolved.descriptor_ids), resolved.executable)
```

Inspect an explicit custom selection of newly registered definitions:

```python
from hddflyzer.chem.descriptors import make_custom_profile, resolve_profile

custom = make_custom_profile(["ExactMolWt", "MaxEStateIndex"])
resolved_custom = resolve_profile(custom, catalog)
print(resolved_custom.descriptor_ids)
```

These examples resolve metadata only. The separately documented Increment 03
engine consumes the resolved catalog/profile architecture without changing
these definitions or profile states.

## Evidence export and package resources

Regenerate the expansion artifact only in a runtime whose live inventory is
the intended source:

```python
import json
from pathlib import Path
from hddflyzer.chem.descriptors import full_catalog_expansion_document

target = Path(
    "hddflyzer/chem/descriptors/data/"
    "rdkit_full_catalog_expansion_2026.03.2.json"
)
payload = json.dumps(
    full_catalog_expansion_document(),
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
) + "\n"
with target.open("w", encoding="utf-8", newline="\n") as handle:
    handle.write(payload)
```

The existing Hatch wheel target packages the complete `hddflyzer` package
tree, so JSON files under `hddflyzer/chem/descriptors/data/` are package
resources. The sdist exclusion `/data` applies only to a repository-root data
directory, not this nested package directory. Runtime inspection uses:

```python
from importlib.resources import files

resource = files("hddflyzer.chem.descriptors").joinpath(
    "data", "rdkit_full_catalog_expansion_2026.03.2.json"
)
assert resource.is_file()
```

An offline `python -m build --no-isolation` followed by ZIP/TAR member
inspection verifies inclusion in both distribution artifacts without installing
or changing dependencies.

## Corrective reviews R01–R09

| Finding | Correction |
|---|---|
| R01 | Archival integrity and live discovery are tested separately; version or registry mismatches are rejected before reconciliation. |
| R02 | The default historical catalog is selected only when the catalog argument is `None`; an explicitly empty catalog remains empty. |
| R03 | The empty custom template remains inspectable and non-executable; an executable configuration with no members is rejected. |
| R04 | Resolution rejects output-name collisions among different selected IDs while preserving overlap between separate profiles. |
| R05 | Every request path validates unique parameter names, known parameters, finite JSON values, and supported JSON types; mutable inputs and profile member collections are defensively snapshotted. |
| R06 | RDKit registry names are grouped before lookup creation; duplicate, missing, and non-callable expected entries preserve their historical ID as explicitly unavailable/unsupported definitions. |
| R07 | The complete-registry proposal is bound to its inventory and exact catalog provenance; incompatible provider versions or catalog membership/metadata require explicit rebuilding. |
| R08 | An unavailable historical RDKit binding preserves its stable identity but records the provider problem and never claims positive callable-object identity. |
| R09 | This report documents expansion scope, inspection examples, pending metadata, hash semantics, deterministic export, and package-resource handling. |

Technical executability remains separate from scientific approval. A custom
configuration can be technically executable with a callable whose scientific
status is still `not_reviewed`.

## Known limitations

- The legacy integrated calculation path still substitutes some errors with
  zero. Increment 03 adds a reliable in-memory engine, but deliberately does
  not migrate or modify that legacy path.
- No descriptor has been newly scientifically validated by registry discovery.
- The 168 newly registered descriptors remain technical candidates, even when
  their live callable identity is structurally verified.
- Definitions, units/conventions, domains, and descriptor-specific profile
  justifications without independent evidence remain explicitly pending.
- The proposed lists are reviewable configurations, not frozen CNR1–Ki
  representations.
- No CNR1–Ki structures were read or calculated.
- No CLI, CSV, manifest, curation, pruning, conformer, selection, resampling,
  dependency, or package-version behavior was changed.
