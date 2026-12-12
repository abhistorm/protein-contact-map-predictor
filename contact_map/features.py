"""Residue-pair features for contact prediction.

For every candidate pair (i, j) with sequence separation >= 6 the
feature vector combines:

* physico-chemical properties of both residues (hydrophobicity,
  charge, volume, polarity) and their products/sums/differences --
  products are the classic signal, since contacts tend to join two
  hydrophobic residues or two oppositely charged ones;
* local window statistics (+/-4 residues): mean hydrophobicity and
  charge, hydrophobic fraction, and helix/strand propensity proxies
  (a poor man's predicted secondary structure from window composition);
* sequence separation terms (log separation, fraction of length,
  inverse separation, medium/long-range indicators);
* co-evolution statistics from the synthetic MSA: mutual information
  between alignment columns over a reduced 5-letter alphabet, the
  average-product-corrected MI (MIp, Dunn et al. 2008), correlations of
  hydrophobicity/charge across homologues, and per-column entropy
  (conservation).

All features are computed from the sequence and MSA only -- never from
the coordinates -- so there is no label leakage.
"""

from __future__ import annotations

import numpy as np

from .amino_acids import (
    CHARGE,
    HELIX_PROPENSITY,
    HYDROPHOBICITY,
    N_CLASSES,
    POLARITY,
    REDUCED_CLASS,
    STRAND_PROPENSITY,
    VOLUME,
)
from .generator import Protein

WINDOW_HALF = 4


def pair_indices(length: int, min_separation: int = 6
                 ) -> tuple[np.ndarray, np.ndarray]:
    """All (i, j) index arrays with j - i >= min_separation."""
    return np.triu_indices(length, k=min_separation)


def window_means(values: np.ndarray, half: int = WINDOW_HALF) -> np.ndarray:
    """Mean of ``values`` over a +/-half window around each position."""
    length = len(values)
    padded = np.concatenate([np.zeros(half), values, np.zeros(half)])
    cumsum = np.concatenate([[0.0], np.cumsum(padded)])
    starts = np.arange(length)
    ends = starts + 2 * half + 1
    # Real-residue count: window [i-half, i+half] intersected with [0, L).
    lo = np.maximum(0, starts - half)
    hi = np.minimum(length, starts + half + 1)
    counts = hi - lo
    sums = cumsum[ends] - cumsum[starts]
    return sums / counts


def column_entropy(msa: np.ndarray) -> np.ndarray:
    """Per-column Shannon entropy (nats) over the reduced alphabet."""
    rows, length = msa.shape
    classes = REDUCED_CLASS[msa]
    entropy = np.zeros(length)
    for cls in range(N_CLASSES):
        p = (classes == cls).mean(axis=0)
        entropy -= np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0)
    return entropy


def mutual_information(msa: np.ndarray, pseudocount: float = 0.5
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Column-pair mutual information and its APC correction.

    Returns ``(mi, mi_apc)``, both (L, L) symmetric matrices with zero
    diagonal.  Joint class counts for all column pairs are obtained
    with one matrix product of the one-hot encoded alignment.
    """
    rows, length = msa.shape
    classes = REDUCED_CLASS[msa]
    one_hot = np.zeros((rows, length * N_CLASSES))
    one_hot[np.arange(rows)[:, None],
            np.arange(length)[None, :] * N_CLASSES + classes] = 1.0
    joint = (one_hot.T @ one_hot).reshape(length, N_CLASSES,
                                          length, N_CLASSES)
    joint = joint + pseudocount
    p_joint = joint / joint.sum(axis=(1, 3), keepdims=True)
    p_i = p_joint.sum(axis=3, keepdims=True)
    p_j = p_joint.sum(axis=1, keepdims=True)
    mi = (p_joint * np.log(p_joint / (p_i * p_j))).sum(axis=(1, 3))
    mi = 0.5 * (mi + mi.T)
    np.fill_diagonal(mi, 0.0)
    # Average product correction (MIp): remove the background level
    # explained by each column's mean MI with all other columns.
    row_mean = mi.sum(axis=1) / max(length - 1, 1)
    overall = mi.sum() / max(length * (length - 1), 1)
    mi_apc = mi - np.outer(row_mean, row_mean) / max(overall, 1e-12)
    np.fill_diagonal(mi_apc, 0.0)
    return mi, mi_apc


def column_correlation(msa: np.ndarray, property_table: np.ndarray
                       ) -> np.ndarray:
    """Pearson correlation of a residue property between MSA columns."""
    values = property_table[msa].astype(float)      # (rows, L)
    centred = values - values.mean(axis=0, keepdims=True)
    scale = np.sqrt((centred ** 2).sum(axis=0))
    scale[scale < 1e-9] = 1.0
    z = centred / scale
    corr = z.T @ z
    np.fill_diagonal(corr, 0.0)
    return corr


FEATURE_NAMES = [
    "hydro_i", "hydro_j", "hydro_product", "hydro_min", "hydro_sum",
    "charge_i", "charge_j", "charge_product", "charge_abs_sum",
    "volume_i", "volume_j", "volume_sum", "volume_abs_diff",
    "polarity_i", "polarity_j", "polarity_product",
    "win_hydro_i", "win_hydro_j", "win_hydro_product", "win_hydro_min",
    "win_charge_i", "win_charge_j", "win_charge_product",
    "win_hydrophobic_frac_i", "win_hydrophobic_frac_j",
    "win_hydrophobic_frac_product",
    "helix_proxy_i", "helix_proxy_j", "helix_proxy_product",
    "strand_proxy_i", "strand_proxy_j", "strand_proxy_product",
    "log_separation", "separation_fraction", "inverse_separation",
    "medium_range", "long_range",
    "mutual_information", "mi_apc",
    "hydrophobicity_correlation", "charge_correlation",
    "entropy_i", "entropy_j", "entropy_product",
]


def build_pair_features(protein: Protein
                        ) -> tuple[np.ndarray, np.ndarray,
                                   np.ndarray, np.ndarray]:
    """Feature matrix, labels and pair indices for one protein.

    Returns ``(X, y, i_idx, j_idx)`` where rows are all candidate pairs
    with separation >= the generator's ``min_separation``.  ``X`` is
    float32 to keep a few hundred proteins' pairs comfortably in RAM.
    """
    length = protein.length
    idx = protein.indices
    i_idx, j_idx = pair_indices(length, protein.config.min_separation)
    separation = (j_idx - i_idx).astype(float)

    hydro = HYDROPHOBICITY[idx]
    charge = CHARGE[idx]
    volume = VOLUME[idx]
    polarity = POLARITY[idx]
    win_hydro = window_means(hydro)
    win_charge = window_means(charge)
    win_hydrophobic_frac = window_means((hydro > 0.2).astype(float))
    helix_proxy = window_means(HELIX_PROPENSITY[idx])
    strand_proxy = window_means(STRAND_PROPENSITY[idx])

    mi, mi_apc = mutual_information(protein.msa)
    hydro_corr = column_correlation(protein.msa, HYDROPHOBICITY)
    charge_corr = column_correlation(protein.msa, CHARGE)
    entropy = column_entropy(protein.msa)

    def pair(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return values[i_idx], values[j_idx]

    h_i, h_j = pair(hydro)
    c_i, c_j = pair(charge)
    v_i, v_j = pair(volume)
    p_i, p_j = pair(polarity)
    wh_i, wh_j = pair(win_hydro)
    wc_i, wc_j = pair(win_charge)
    wf_i, wf_j = pair(win_hydrophobic_frac)
    hx_i, hx_j = pair(helix_proxy)
    st_i, st_j = pair(strand_proxy)
    e_i, e_j = pair(entropy)

    columns = [
        h_i, h_j, h_i * h_j, np.minimum(h_i, h_j), h_i + h_j,
        c_i, c_j, c_i * c_j, np.abs(c_i) + np.abs(c_j),
        v_i, v_j, v_i + v_j, np.abs(v_i - v_j),
        p_i, p_j, p_i * p_j,
        wh_i, wh_j, wh_i * wh_j, np.minimum(wh_i, wh_j),
        wc_i, wc_j, wc_i * wc_j,
        wf_i, wf_j, wf_i * wf_j,
        hx_i, hx_j, hx_i * hx_j,
        st_i, st_j, st_i * st_j,
        np.log(separation), separation / length, 10.0 / separation,
        ((separation >= 12) & (separation < 24)).astype(float),
        (separation >= 24).astype(float),
        mi[i_idx, j_idx], mi_apc[i_idx, j_idx],
        hydro_corr[i_idx, j_idx], charge_corr[i_idx, j_idx],
        e_i, e_j, e_i * e_j,
    ]
    X = np.column_stack(columns).astype(np.float32)
    y = protein.contact_map[i_idx, j_idx].astype(int)
    return X, y, i_idx, j_idx


class Standardizer:
    """Column-wise z-score normalisation fitted on training pairs."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0, dtype=np.float64)
        scale = X.std(axis=0, dtype=np.float64)
        scale[scale < 1e-8] = 1.0
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer must be fitted before use")
        return ((X - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
