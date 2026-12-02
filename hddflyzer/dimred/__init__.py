# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Dimensionality reduction module for HDDFlyzer.

Submodules
----------
pca             : PCA for individual collections (BASE and HDDF spaces)
pca_joint       : Joint PCA for two collections
tsne            : t-SNE from Tanimoto matrix, descriptors, or pruned features
umap            : UMAP from Tanimoto matrix, descriptors, or pruned features
"""

from . import pca as pca
from . import pca_joint as pca_joint
from . import tsne as tsne
from . import umap as umap

align_pc_signs = pca.align_pc_signs
compute_pca = pca.compute_pca
run_pca = pca.run
run_pca_joint = pca_joint.run
run_joint_pca = pca_joint.run_joint_pca
run_tsne_tanimoto = tsne.run_tanimoto
run_tsne_features = tsne.run_features
run_tsne_pruning = tsne.run_pruning
DEFAULT_N_NEIGHBORS = umap.DEFAULT_N_NEIGHBORS
DEFAULT_MIN_DIST = umap.DEFAULT_MIN_DIST
run_umap_features = umap.run_features
run_umap_tanimoto = umap.run_tanimoto
run_umap_pruning = umap.run_pruning
