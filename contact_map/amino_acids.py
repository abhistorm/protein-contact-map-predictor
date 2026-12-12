"""Amino-acid property tables used by the synthetic generator and features.

The property values are standard textbook scales (Kyte-Doolittle
hydrophobicity, approximate side-chain volumes, Chou-Fasman style
secondary-structure propensities).  They are used only to drive a
*synthetic* generative model; no real protein data is involved anywhere
in this project.
"""

from __future__ import annotations

import numpy as np

#: Canonical amino-acid order used for integer encoding everywhere.
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ORDER)}
N_AA = len(AA_ORDER)

# Kyte-Doolittle hydrophobicity, rescaled to roughly [-1, 1] (divided by 4.5).
HYDROPHOBICITY = np.array(
    [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
     1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]
) / 4.5

# Formal side-chain charge at neutral pH (histidine counted as +0.1).
CHARGE = np.array(
    [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0,
     0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
)

# Approximate residue volumes (cubic angstroms), rescaled to roughly [0, 1].
VOLUME = np.array(
    [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
     162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6]
) / 227.8

# Polarity scale (Grantham), rescaled to roughly [0, 1].
POLARITY = np.array(
    [8.1, 5.5, 13.0, 12.3, 5.2, 9.0, 10.4, 5.2, 11.3, 4.9,
     5.7, 11.6, 8.0, 10.5, 10.5, 9.2, 8.6, 5.9, 5.4, 6.2]
) / 13.0

# Chou-Fasman style propensities (values > 1 favour the structure).
HELIX_PROPENSITY = np.array(
    [1.42, 0.70, 1.01, 1.51, 1.13, 0.57, 1.00, 1.08, 1.16, 1.21,
     1.45, 0.67, 0.57, 1.11, 0.98, 0.77, 0.83, 1.06, 1.08, 0.69]
)
STRAND_PROPENSITY = np.array(
    [0.83, 1.19, 0.54, 0.37, 1.38, 0.75, 0.87, 1.60, 0.74, 1.30,
     1.30, 0.89, 0.55, 0.89, 0.93, 0.75, 1.19, 1.70, 1.37, 1.47]
)

# Reduced 5-letter alphabet for co-evolution statistics.  A full 20x20
# contingency table is far too sparse for a shallow synthetic MSA, so
# residues are grouped by physico-chemical class, as is common in classic
# contact-prediction work.
#   0 hydrophobic, 1 polar, 2 positively charged, 3 negatively charged,
#   4 special (glycine / proline)
_CLASS_OF = {
    "A": 0, "V": 0, "I": 0, "L": 0, "M": 0, "F": 0, "W": 0, "Y": 0,
    "S": 1, "T": 1, "N": 1, "Q": 1, "C": 1,
    "K": 2, "R": 2, "H": 2,
    "D": 3, "E": 3,
    "G": 4, "P": 4,
}
REDUCED_CLASS = np.array([_CLASS_OF[aa] for aa in AA_ORDER], dtype=int)
N_CLASSES = 5
CLASS_MEMBERS = [np.where(REDUCED_CLASS == c)[0] for c in range(N_CLASSES)]

#: Partner class preferred across a contact in the synthetic MSA model:
#: hydrophobic pairs with hydrophobic, opposite charges pair together,
#: polar pairs with polar, and special residues pair with polar partners.
PARTNER_CLASS = np.array([0, 1, 3, 2, 1], dtype=int)


def sequence_to_indices(sequence: str) -> np.ndarray:
    """Encode an amino-acid string as integer indices into ``AA_ORDER``."""
    try:
        return np.array([AA_TO_INDEX[aa] for aa in sequence], dtype=int)
    except KeyError as exc:  # pragma: no cover - trivial guard
        raise ValueError(f"unknown amino acid: {exc.args[0]!r}") from exc


def indices_to_sequence(indices: np.ndarray) -> str:
    """Decode integer indices back into an amino-acid string."""
    return "".join(AA_ORDER[int(i)] for i in indices)
