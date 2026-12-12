"""Tests for the synthetic protein generator."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contact_map.amino_acids import AA_ORDER, HYDROPHOBICITY  # noqa: E402
from contact_map.generator import (  # noqa: E402
    GeneratorConfig,
    burial_from_coords,
    contact_map_from_coords,
    generate_dataset,
    generate_protein,
    sample_secondary_structure,
)


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proteins = generate_dataset(8, seed=123)

    def test_lengths_in_range(self):
        config = GeneratorConfig()
        for protein in self.proteins:
            self.assertGreaterEqual(protein.length, config.min_length)
            self.assertLessEqual(protein.length, config.max_length)
            self.assertEqual(len(protein.sequence), protein.length)
            self.assertTrue(set(protein.sequence) <= set(AA_ORDER))

    def test_contact_map_symmetric_and_masked(self):
        for protein in self.proteins:
            contacts = protein.contact_map
            self.assertTrue(np.array_equal(contacts, contacts.T))
            self.assertFalse(np.diag(contacts).any())
            length = protein.length
            separation = np.abs(np.arange(length)[:, None]
                                - np.arange(length)[None, :])
            # No contacts inside the excluded near-diagonal band.
            self.assertFalse(contacts[separation < 6].any())

    def test_contacts_match_distance_threshold(self):
        for protein in self.proteins:
            expected = (protein.distances < 8.0)
            length = protein.length
            separation = np.abs(np.arange(length)[:, None]
                                - np.arange(length)[None, :])
            expected &= separation >= 6
            self.assertTrue(np.array_equal(expected, protein.contact_map))

    def test_contact_rate_is_sparse_but_nonempty(self):
        for protein in self.proteins:
            i_idx, j_idx = np.triu_indices(protein.length, k=6)
            rate = protein.contact_map[i_idx, j_idx].mean()
            self.assertGreater(rate, 0.005)
            self.assertLess(rate, 0.20)
            self.assertGreater(protein.n_contacts, 0)

    def test_bond_lengths_near_ca_spacing(self):
        for protein in self.proteins:
            bonds = np.linalg.norm(np.diff(protein.coords, axis=0), axis=1)
            self.assertGreater(bonds.mean(), 3.2)
            self.assertLess(bonds.mean(), 4.4)

    def test_generator_determinism(self):
        first = generate_protein(np.random.default_rng(99))
        second = generate_protein(np.random.default_rng(99))
        self.assertEqual(first.sequence, second.sequence)
        self.assertTrue(np.allclose(first.coords, second.coords))
        self.assertTrue(np.array_equal(first.contact_map,
                                       second.contact_map))
        self.assertTrue(np.array_equal(first.msa, second.msa))

    def test_different_seeds_differ(self):
        first = generate_protein(np.random.default_rng(1))
        second = generate_protein(np.random.default_rng(2))
        self.assertNotEqual(first.sequence, second.sequence)

    def test_msa_shape_and_alphabet(self):
        config = GeneratorConfig()
        for protein in self.proteins:
            self.assertEqual(protein.msa.shape,
                             (config.msa_rows, protein.length))
            self.assertGreaterEqual(protein.msa.min(), 0)
            self.assertLess(protein.msa.max(), 20)

    def test_core_residues_more_hydrophobic_than_surface(self):
        # The generative model's central signal: burial drives
        # hydrophobicity, so core residues must be more hydrophobic
        # on average across many proteins.
        core, surface = [], []
        for protein in generate_dataset(30, seed=5):
            hydro = HYDROPHOBICITY[protein.indices]
            core.append(hydro[protein.burial > 0.75].mean())
            surface.append(hydro[protein.burial < 0.25].mean())
        self.assertGreater(np.mean(core), np.mean(surface) + 0.1)

    def test_secondary_structure_alphabet(self):
        ss = sample_secondary_structure(80, np.random.default_rng(0))
        self.assertEqual(len(ss), 80)
        self.assertTrue(set(ss) <= {"H", "E", "C"})

    def test_contact_map_from_coords_hand_example(self):
        coords = np.array([[0.0, 0, 0], [3.8, 0, 0], [7.6, 0, 0],
                           [11.4, 0, 0], [15.2, 0, 0], [19.0, 0, 0],
                           [22.8, 0, 0], [1.0, 1.0, 0]])
        contacts, distances = contact_map_from_coords(coords, 8.0, 6)
        # Residue 7 sits next to residue 0 (separation 7): a contact.
        self.assertTrue(contacts[0, 7])
        self.assertTrue(contacts[7, 0])
        # Residues 0 and 1 are close but separation 1: masked out.
        self.assertFalse(contacts[0, 1])
        self.assertAlmostEqual(distances[0, 1], 3.8)

    def test_burial_bounds(self):
        protein = self.proteins[0]
        burial = burial_from_coords(protein.coords)
        self.assertGreaterEqual(burial.min(), 0.0)
        self.assertLessEqual(burial.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
