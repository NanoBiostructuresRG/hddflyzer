# HDDFlyzer

<section class="hdf-hero">
  <div class="hdf-hero__content">
    <p class="hdf-eyebrow">Cheminformatics descriptor-space analysis</p>
    <div class="hdf-brand" aria-label="HDDFlyzer">
      <span class="hdf-dotmark" aria-hidden="true">
        <span></span><span></span><span></span>
        <span></span><span></span><span></span>
        <span></span><span></span><span></span>
      </span>
      <span class="hdf-wordmark">HDDFlyzer</span>
    </div>
    <p class="hdf-subtitle">Traceable, reproducible molecular descriptor-space workflows for CLI and Python.</p>

    <div class="hdf-actions">
      <a class="md-button md-button--primary" href="usage/#installation">Install</a>
      <a class="md-button" href="usage/#quick-start">Quick start</a>
      <a class="md-button" href="api/">API Reference</a>
      <a class="md-button" href="changelog/">Changelog</a>
    </div>

    <div class="hdf-badges">
      <a href="https://github.com/NanoBiostructuresRG/hddflyzer/actions/workflows/ci.yml"><img src="https://github.com/NanoBiostructuresRG/hddflyzer/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
      <a href="https://pypi.org/project/hddflyzer/"><img src="https://img.shields.io/pypi/v/hddflyzer.svg" alt="PyPI"></a>
      <a href="https://pypi.org/project/hddflyzer/"><img src="https://img.shields.io/pypi/pyversions/hddflyzer.svg" alt="Python versions"></a>
      <a href="https://github.com/NanoBiostructuresRG/hddflyzer/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-LGPL_v3-blue.svg" alt="License: LGPL v3"></a>
    </div>
  </div>
</section>

!!! note "Pre-stable"
    HDDFlyzer is currently in Alpha-stage development. The public API is being
    hardened before stability is declared.

<section class="hdf-panel">
  <div class="hdf-grid hdf-grid--three">
    <article class="hdf-card">
      <span class="hdf-card__icon">REG</span>
      <h3>Registry</h3>
      <p>Build a canonical molecule registry from local CSV collections.</p>
    </article>

    <article class="hdf-card">
      <span class="hdf-card__icon">DSC</span>
      <h3>Descriptors &amp; similarity</h3>
      <p>Compute explicitly selected molecular descriptors and Tanimoto similarity matrices with recorded provenance.</p>
    </article>

    <article class="hdf-card">
      <span class="hdf-card__icon">VIZ</span>
      <h3>Projection &amp; visualization</h3>
      <p>Reduce compatible molecular spaces with PCA, t-SNE, and UMAP, then generate figures for inspection.</p>
    </article>
  </div>
</section>

## Why HDDFlyzer?

Exploratory cheminformatics often starts with a practical question: how are the molecules in a collection distributed across a descriptor space? In practice, answering that question usually requires several connected steps. The input molecules are prepared, descriptors or fingerprints are calculated, similarity relationships are computed, dimensionality-reduction methods are applied, and figures are generated for inspection.

When these steps are handled with separate scripts, notebooks, or output folders, the analysis can become difficult to revisit. A figure may exist without an obvious link to the molecule table behind it. A projection file may be separated from the descriptors or similarity matrix used to create it. After several runs, it may be unclear which outputs belong together, which parameters were used, or whether two visualizations were generated from comparable molecular representations.

**HDDFlyzer** (High-Dimensional Descriptor-based Feature Space Analyzer) addresses this fragmentation by treating the prepared molecular dataset as the anchor of the analysis. It provides a local, CLI-first workflow with a Python API for organizing descriptor-space exploration as a connected computational record. Each run links the molecule registry, descriptor tables, Tanimoto similarity outputs, PCA, t-SNE, and UMAP coordinates, figures, manifests, and execution metadata within a structured result folder.

This connected record allows completed analyses to be revisited, inspected, compared, and extended while preserving the relationship between molecules, computed representations, and downstream artifacts.

## Molecular Features Represented

The catalog contains descriptor identities with distinct technical and scientific statuses. The following examples illustrate its coverage, not a default executable profile or a closed scientific taxonomy. Ordinary strict calculation requires an explicit supported 1D/2D selection. Candidate descriptors, pending HDDF scores, and deferred 3D descriptors are not enabled merely by registration.

| Illustrative aspect | Representative catalog identities |
|---|---|
| Size and composition | `MW`, `HeavyAtomCount`, `HeavyAtomMolWt`, `NumHeteroatoms`, `NumValenceElectrons` |
| Polarity and molecular surface | `TPSA`, `LabuteASA`, `MolMR`, `PolarSurfaceArea_Fraction`, `PolarAtom_Fraction` |
| Hydrogen bonding | `NumHDonors`, `NumHAcceptors`, `NHOHCount`, `NOCount`, `HDonor_Acceptor_Ratio` |
| Lipophilicity and refractivity | `MolLogP`, `MolLogP_MW_Ratio`, `SlogP_VSA1`, `SlogP_VSA2` |
| Rings, flexibility, and topology | `RingCount`, `NumRotatableBonds`, `FractionCSP3`, `BalabanJ`, `BertzCT`, `Kappa1`, `NumAromaticRings` |
| Electronic and VSA descriptors | `MaxPartialCharge`, `MinPartialCharge`, `PEOE_VSA1`, `SMR_VSA1` |
| Shape-related descriptors | `PMI1`, `PMI2`, `PMI3`, `NPR1`, `NPR2` |
| Composite molecular scores | `QED`, `LeadLikeness_Score`, `Pharma_Complexity`, `Synthetic_Accessibility`, `Desirability_Profile` |

Fingerprint/Tanimoto outputs such as `morgan_tanimoto`, `atompair_tanimoto`, and `maccs_tanimoto` are structural similarity relationships. PCA, t-SNE, and UMAP coordinates are derived projections created from descriptor or similarity spaces, not original molecular features.

### Descriptor-Space Provenance

In HDDFlyzer, a plot is treated as the visible outcome of a computational path. That path includes the molecular collection, the descriptor or similarity representation, the dimensionality-reduction method, and the parameters used during execution.

By keeping these elements together, HDDFlyzer makes it easier to inspect generated artifacts. Verified intrinsic matrices and selected derived products have additional consistency checks. Scientific use requires an independent audit of source-to-registry identity; the inherited preparation step may change identifier tokens or omit rows. See [Usage](usage.md#input-data) for the limitations.

<section class="hdf-figure-pair">
  <figure>
    <img src="assets/fingerprint_results.png" alt="Fingerprint-based descriptor and similarity results generated by HDDFlyzer">
    <figcaption>Fingerprint-derived molecular relationships.</figcaption>
  </figure>

  <figure>
    <img src="assets/pca_base_desirability_aocd.png" alt="PCA projection example generated from an HDDFlyzer descriptor-space workflow">
    <figcaption>Descriptor-space projection from a reconstructed run.</figcaption>
  </figure>
</section>

## What You Provide and Receive

| You provide | HDDFlyzer returns |
|---|---|
| A local molecular collection in CSV format. | A structured `results/<tag>/` folder with all outputs. |
| A dataset tag, explicit descriptor profile, and compatible workflow parameters. | Descriptor tables, similarity matrices, or projection coordinates for the requested successful stages. |
| Optional group definitions for comparison. | Figures, metadata, a manifest, and a workflow summary. |

## Citation

```text
Contreras-Torres, F. F., & Saldivar-Gonzalez, F. I. (2026). HDDFlyzer: High-Dimensional Descriptor-based Feature Space Analyzer (Version v0.1.6) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20707296
```

## License

This project is licensed under the terms of the
[GNU Lesser General Public License v3.0 or later](https://github.com/NanoBiostructuresRG/hddflyzer/blob/main/LICENSE).
SPDX identifier: `LGPL-3.0-or-later`.
