"""Protein contact-map prediction on fully synthetic proteins.

Predicts residue-residue contacts from amino-acid sequence (plus a
synthetic MSA) with a from-scratch NumPy MLP.  All data is generated
in code from a latent 3D structure model -- see
:mod:`contact_map.generator` for the generative process and its
limitations.  No real PDB data and no biological or clinical claims.
"""

from .baseline import (
    SeparationLogisticRegression,
    hydrophobicity_product_scores,
    mutual_information_scores,
)
from .features import FEATURE_NAMES, Standardizer, build_pair_features
from .generator import GeneratorConfig, Protein, generate_dataset, generate_protein
from .metrics import (
    average_precision,
    evaluate_dataset,
    evaluate_protein,
    precision_at_k,
    roc_auc,
)
from .model import MLPClassifier

__all__ = [
    "FEATURE_NAMES",
    "GeneratorConfig",
    "MLPClassifier",
    "Protein",
    "SeparationLogisticRegression",
    "Standardizer",
    "average_precision",
    "build_pair_features",
    "evaluate_dataset",
    "evaluate_protein",
    "generate_dataset",
    "generate_protein",
    "hydrophobicity_product_scores",
    "mutual_information_scores",
    "precision_at_k",
    "roc_auc",
]
