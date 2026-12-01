# SPDX-License-Identifier: LGPL-3.0-or-later

"""
HDDFlyzer
=========
High-Dimensional Descriptor-based Feature Space Analyzer.

A scientific toolkit for molecular descriptor analysis,
chemical space visualization, and pharmacological similarity
of organic compound collections.

Modules
-------
data      : Local molecule registry
annotate  : External annotations
chem      : Feature engineering, statistics, similarity
dimred    : Dimensionality reduction (PCA, t-SNE, UMAP)
viz       : Visualization and plotting
utils     : Shared utilities (I/O, colors, descriptors)
config    : Static configuration (descriptor definitions)
"""

from hddflyzer.version import __version__ as __version__

__author__ = "Flavio F. Contreras-Torres"
