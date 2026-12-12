"""Synthetic protein generation: sequence, 3D trace, contact map, MSA.

IMPORTANT -- everything here is synthetic.  No PDB structures, no real
sequences and no experimental data are used.  Each "protein" is produced
by the following latent generative model, designed so that the sequence
carries genuine but noisy signal about the structure:

1.  A secondary-structure segmentation (helix / strand / loop segments)
    is sampled for a chain of 50-110 residues.
2.  A C-alpha-like 3D trace is built segment by segment.  Helices use
    real alpha-helix geometry (100 degree turn, 1.5 A rise, 2.3 A
    radius, giving a 3.8 A C-alpha spacing), strands are extended, and
    loops are persistent random walks.  Each new segment axis is biased
    toward the centroid of the chain built so far, which folds the chain
    back over itself into a compact-ish globule.
3.  The trace is relaxed with a simple force field: bond springs,
    excluded-volume repulsion, and a weak pull toward the centroid.
4.  The amino-acid sequence is sampled *conditioned on the structure*:
    buried (core) positions prefer hydrophobic residues, surface
    positions prefer polar/charged residues, and helix/strand positions
    follow secondary-structure propensities.  Sampling is stochastic, so
    the sequence only partially reveals the structure.
5.  A second relaxation adds physico-chemical forces -- hydrophobic
    attraction and charge-charge interaction between sequence-distant
    residues -- plus thermal noise.  Contacts therefore correlate with
    hydrophobicity products and charge complementarity, again noisily.
6.  A contact is defined as C-alpha distance < 8 A (synthetic units,
    same scale as the 3.8 A bond) with sequence separation >= 6.
7.  A synthetic multiple sequence alignment (MSA) of mutated homologues
    is generated.  Homologues are sampled from the site profiles with
    pair coupling at contacting positions (a Potts-model-flavoured
    process: the partner residue class across a contact is redrawn with
    some probability), which creates the co-evolution signal that
    mutual-information features exploit in classic contact prediction.

Real contact prediction from sequence is far harder than this toy
problem; the point of the project is a clean, fully controlled
benchmark where the ground truth and the signal sources are known.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .amino_acids import (
    CHARGE,
    CLASS_MEMBERS,
    HELIX_PROPENSITY,
    HYDROPHOBICITY,
    PARTNER_CLASS,
    REDUCED_CLASS,
    STRAND_PROPENSITY,
    indices_to_sequence,
)

BOND_LENGTH = 3.8  # C-alpha spacing, angstrom-like synthetic units


@dataclass
class GeneratorConfig:
    """Knobs of the synthetic generative model (see module docstring)."""

    min_length: int = 50
    max_length: int = 110
    contact_threshold: float = 8.0
    min_separation: int = 6
    # Segment-axis bias toward the running centroid (chain compaction).
    centroid_bias: float = 0.8
    # Weak harmonic pull toward the centroid during relaxation.
    centroid_k: float = 0.005
    # Strength of hydrophobic / electrostatic pair forces in relaxation 2.
    hydrophobic_k: float = 0.06
    charge_k: float = 0.06
    # How strongly burial drives hydrophobicity in sequence sampling.
    burial_weight: float = 2.8
    # Synthetic MSA: rows, per-site wild-type retention, contact coupling.
    msa_rows: int = 48
    msa_keep: float = 0.55
    msa_coupling: float = 0.15


@dataclass
class Protein:
    """One synthetic protein: sequence, structure, contacts and MSA."""

    indices: np.ndarray          # (L,) amino-acid indices
    coords: np.ndarray           # (L, 3) C-alpha-like coordinates
    secondary_structure: str     # length-L string over {H, E, C}
    contact_map: np.ndarray      # (L, L) bool, separation >= min_separation
    distances: np.ndarray        # (L, L) pairwise distances
    burial: np.ndarray           # (L,) in [0, 1]; 1 = deepest core
    site_probs: np.ndarray       # (L, 20) sequence-sampling profile
    msa: np.ndarray              # (M, L) homologue amino-acid indices
    config: GeneratorConfig = field(default_factory=GeneratorConfig)

    @property
    def length(self) -> int:
        return len(self.indices)

    @property
    def sequence(self) -> str:
        return indices_to_sequence(self.indices)

    @property
    def n_contacts(self) -> int:
        return int(np.triu(self.contact_map, k=1).sum())

    def radius_of_gyration(self) -> float:
        centred = self.coords - self.coords.mean(axis=0)
        return float(np.sqrt((centred ** 2).sum(axis=1).mean()))


# --------------------------------------------------------------------------
# Step 1-2: secondary structure and backbone trace
# --------------------------------------------------------------------------

def sample_secondary_structure(length: int, rng: np.random.Generator) -> str:
    """Partition the chain into helix/strand/loop segments of 5-15."""
    ss = np.empty(length, dtype="<U1")
    i = 0
    while i < length:
        seg_len = min(length - i, int(rng.integers(5, 16)))
        ss[i:i + seg_len] = rng.choice(
            ["H", "E", "C"], p=[0.38, 0.27, 0.35]
        )
        i += seg_len
    return "".join(ss)


def _orthonormal_frame(axis: np.ndarray, rng: np.random.Generator):
    """Two unit vectors perpendicular to ``axis`` (and each other)."""
    u = rng.normal(size=3)
    u -= axis * np.dot(u, axis)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _segment_coords(kind: str, n: int, axis: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Local coordinates of one secondary-structure segment."""
    u, v = _orthonormal_frame(axis, rng)
    k = np.arange(n)
    if kind == "H":
        # Alpha helix: 100 deg/residue, 1.5 A rise, 2.3 A radius.
        angle = np.deg2rad(100.0) * k
        return (axis[None, :] * (1.5 * k)[:, None]
                + 2.3 * (np.cos(angle)[:, None] * u
                         + np.sin(angle)[:, None] * v))
    if kind == "E":
        # Extended strand with alternating side offset (pleat).
        return (axis[None, :] * (3.3 * k)[:, None]
                + (0.7 * ((k % 2) * 2 - 1))[:, None] * u)
    # Loop: persistent random walk along the segment axis.
    local = np.zeros((n, 3))
    step = axis.copy()
    point = np.zeros(3)
    for t in range(n):
        local[t] = point
        step = 0.35 * step + 0.65 * rng.normal(size=3) + 0.4 * axis
        step /= np.linalg.norm(step)
        point = point + BOND_LENGTH * step
    return local


def build_trace(length: int, ss: str, rng: np.random.Generator,
                centroid_bias: float) -> np.ndarray:
    """Assemble segment coordinates into one folded chain trace.

    Each new segment axis points partly toward the centroid of the part
    built so far, which is what makes the chain fold back on itself and
    form long-range contacts instead of wandering off as a coil.
    """
    pos = np.zeros((length, 3))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    i = 0
    while i < length:
        j = i
        while j < length and ss[j] == ss[i]:
            j += 1
        if i > 0:
            to_centroid = pos[:i].mean(axis=0) - pos[i - 1]
            norm = np.linalg.norm(to_centroid)
            if norm > 1e-9:
                to_centroid = to_centroid / norm
            axis = (centroid_bias * to_centroid
                    + rng.normal(size=3) + 0.3 * axis)
            axis /= np.linalg.norm(axis)
        local = _segment_coords(ss[i], j - i, axis, rng)
        if i == 0:
            pos[i:j] = local
        else:
            pos[i:j] = local - local[0] + pos[i - 1] + BOND_LENGTH * axis
        i = j
    return pos


# --------------------------------------------------------------------------
# Step 3/5: force-field relaxation
# --------------------------------------------------------------------------

def relax(pos: np.ndarray, indices: np.ndarray, rng: np.random.Generator,
          iters: int, centroid_k: float, hydrophobic_k: float = 0.0,
          charge_k: float = 0.0, noise: float = 0.0) -> np.ndarray:
    """Relax a trace under bond, repulsion and optional pair forces.

    Forces are computed in matrix form.  For pair (i, j) the scalar
    coefficient ``coef[i, j]`` multiplies the unit vector from j to i,
    so positive coefficients repel and negative ones attract.  With
    ``w = coef / distance`` the total force is
    ``rowsum(w) * pos - w @ pos``.
    """
    pos = pos.copy()
    length = len(pos)
    idx = np.arange(length)
    separation = np.abs(idx[:, None] - idx[None, :])
    hydro = np.maximum(HYDROPHOBICITY[indices], 0.0)
    charge = CHARGE[indices]
    hydro_pair = hydro[:, None] * hydro[None, :]
    charge_pair = charge[:, None] * charge[None, :]
    bond = separation == 1
    non_bonded = separation > 1
    distant = separation >= 6

    for _ in range(iters):
        sq = (pos ** 2).sum(axis=1)
        dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * pos @ pos.T,
                           1e-9)
        dist = np.sqrt(dist2)
        coef = np.zeros((length, length))
        # Bond springs keep the C-alpha spacing near 3.8.
        coef += np.where(bond, -0.35 * (dist - BOND_LENGTH), 0.0)
        # Excluded volume: non-bonded residues repel below 5.0.
        coef += np.where(non_bonded & (dist < 5.0),
                         0.4 * (5.0 - dist), 0.0)
        if hydrophobic_k > 0:
            coef += np.where(
                distant & (dist < 13.0),
                -hydrophobic_k * hydro_pair * np.maximum(0.0, 1 - dist / 13.0),
                0.0)
        if charge_k > 0:
            # Same-sign charges repel, opposite signs attract.
            coef += np.where(
                distant & (dist < 13.0),
                charge_k * charge_pair * np.maximum(0.0, 1 - dist / 13.0),
                0.0)
        w = coef / dist
        np.fill_diagonal(w, 0.0)
        force = w.sum(axis=1)[:, None] * pos - w @ pos
        force += -centroid_k * (pos - pos.mean(axis=0))
        pos += np.clip(force, -0.35, 0.35)
        if noise > 0:
            pos += rng.normal(scale=noise, size=pos.shape)
    return pos


# --------------------------------------------------------------------------
# Step 4: sequence sampling conditioned on structure
# --------------------------------------------------------------------------

def burial_from_coords(coords: np.ndarray) -> np.ndarray:
    """Burial in [0, 1] from distance to the centroid (1 = core)."""
    dist = np.linalg.norm(coords - coords.mean(axis=0), axis=1)
    span = dist.max() - dist.min()
    if span < 1e-9:
        return np.full(len(coords), 0.5)
    return 1.0 - (dist - dist.min()) / span


def site_profiles(burial: np.ndarray, ss: str,
                  burial_weight: float) -> np.ndarray:
    """Per-site amino-acid probabilities given burial and structure."""
    length = len(burial)
    centred_burial = (burial - 0.5) * 2.0          # in [-1, 1]
    logits = np.zeros((length, 20))
    # Core positions favour hydrophobic residues, surface positions
    # favour polar/charged ones.
    logits += (burial_weight * centred_burial)[:, None] * HYDROPHOBICITY[None, :]
    logits += (-0.8 * centred_burial)[:, None] * np.abs(CHARGE)[None, :]
    ss_array = np.array(list(ss))
    logits[ss_array == "H"] += 1.2 * np.log(HELIX_PROPENSITY)
    logits[ss_array == "E"] += 1.2 * np.log(STRAND_PROPENSITY)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def sample_from_profiles(probs: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Draw one amino acid per site from rows of ``probs``."""
    cdf = np.cumsum(probs, axis=1)
    draws = rng.random(len(probs))
    return (draws[:, None] > cdf).sum(axis=1)


# --------------------------------------------------------------------------
# Step 7: synthetic MSA with contact coupling (co-evolution signal)
# --------------------------------------------------------------------------

def generate_msa(indices: np.ndarray, site_probs: np.ndarray,
                 contact_pairs: list[tuple[int, int]],
                 rng: np.random.Generator, config: GeneratorConfig
                 ) -> np.ndarray:
    """Mutated homologues with pair coupling at contacting positions.

    Each homologue keeps the wild-type residue with probability
    ``msa_keep`` and otherwise resamples from the site profile.  Then,
    for every contact (i, j), each homologue redraws residue j with
    probability ``msa_coupling`` from the physico-chemical class that
    partners residue i's class (hydrophobic-hydrophobic, opposite
    charges, ...).  This is a deliberately simple stand-in for the
    coupled substitution process that creates co-evolution in real
    alignments, and it is what mutual-information features can detect.
    """
    length = len(indices)
    rows = config.msa_rows
    cdf = np.cumsum(site_probs, axis=1)
    draws = rng.random((rows, length))
    msa = (draws[:, :, None] > cdf[None, :, :]).sum(axis=2)
    keep = rng.random((rows, length)) < config.msa_keep
    msa = np.where(keep, indices[None, :], msa)

    if not contact_pairs:
        return msa
    # Padded lookup table of class members for vectorised redraws.
    max_members = max(len(members) for members in CLASS_MEMBERS)
    member_table = np.zeros((len(CLASS_MEMBERS), max_members), dtype=int)
    member_counts = np.zeros(len(CLASS_MEMBERS), dtype=int)
    for cls, members in enumerate(CLASS_MEMBERS):
        member_table[cls, :len(members)] = members
        member_counts[cls] = len(members)
    masks = rng.random((len(contact_pairs), rows)) < config.msa_coupling
    draws = rng.random((len(contact_pairs), rows))
    for contact_idx, (i, j) in enumerate(contact_pairs):
        mask = masks[contact_idx]
        if not mask.any():
            continue
        partner = PARTNER_CLASS[REDUCED_CLASS[msa[mask, i]]]
        member_pick = (draws[contact_idx][mask]
                       * member_counts[partner]).astype(int)
        msa[mask, j] = member_table[partner, member_pick]
    return msa


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------

def contact_map_from_coords(coords: np.ndarray, threshold: float,
                            min_separation: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise distances and the boolean contact map.

    A contact requires distance < ``threshold`` and sequence separation
    >= ``min_separation``.  The map is symmetric with a False diagonal
    and False near-diagonal band.
    """
    diff = coords[:, None, :] - coords[None, :, :]
    distances = np.linalg.norm(diff, axis=2)
    idx = np.arange(len(coords))
    separation = np.abs(idx[:, None] - idx[None, :])
    contacts = (distances < threshold) & (separation >= min_separation)
    return contacts, distances


def generate_protein(rng: np.random.Generator,
                     config: GeneratorConfig | None = None) -> Protein:
    """Generate one synthetic protein end to end (see module docstring)."""
    config = config or GeneratorConfig()
    length = int(rng.integers(config.min_length, config.max_length + 1))
    ss = sample_secondary_structure(length, rng)
    coords = build_trace(length, ss, rng, config.centroid_bias)
    # First relaxation: geometry only (sequence not sampled yet).
    coords = relax(coords, np.zeros(length, dtype=int), rng, iters=60,
                   centroid_k=config.centroid_k)
    burial = burial_from_coords(coords)
    probs = site_profiles(burial, ss, config.burial_weight)
    indices = sample_from_profiles(probs, rng)
    # Second relaxation: physico-chemical forces + thermal noise.
    coords = relax(coords, indices, rng, iters=50,
                   centroid_k=config.centroid_k,
                   hydrophobic_k=config.hydrophobic_k,
                   charge_k=config.charge_k, noise=0.03)
    contacts, distances = contact_map_from_coords(
        coords, config.contact_threshold, config.min_separation)
    burial = burial_from_coords(coords)
    pair_i, pair_j = np.where(np.triu(contacts, k=1))
    msa = generate_msa(indices, probs, list(zip(pair_i.tolist(),
                                                pair_j.tolist())),
                       rng, config)
    return Protein(indices=indices, coords=coords, secondary_structure=ss,
                   contact_map=contacts, distances=distances, burial=burial,
                   site_probs=probs, msa=msa, config=config)


def generate_dataset(n_proteins: int, seed: int,
                     config: GeneratorConfig | None = None
                     ) -> list[Protein]:
    """Generate ``n_proteins`` synthetic proteins with a fixed seed."""
    rng = np.random.default_rng(seed)
    return [generate_protein(rng, config) for _ in range(n_proteins)]
