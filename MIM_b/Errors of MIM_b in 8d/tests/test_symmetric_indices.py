import math

import torch

from symmetric_indices import SymmetricIndices


def test_d8_index_counts_and_unique_maps():
    indices = SymmetricIndices.build(8)
    assert indices.n_pairs == math.comb(9, 2) == 36
    assert indices.n_triples == math.comb(10, 3) == 120
    assert indices.n_quads == math.comb(11, 4) == 330
    assert len(set(indices.pair_to_index.values())) == 36
    assert len(set(indices.triple_to_index.values())) == 120
    assert len(set(indices.quad_to_index.values())) == 330


def test_maps_are_permutation_invariant():
    indices = SymmetricIndices.build(4)
    pair_matrix = indices.pair_matrix("cpu")
    assert pair_matrix[1, 3] == pair_matrix[3, 1]
    triple_matrix = indices.triple_from_pair_matrix("cpu")
    pair_13 = indices.pair_to_index[(1, 3)]
    expected = indices.triple_to_index[(0, 1, 3)]
    assert triple_matrix[pair_13, 0] == expected
    assert torch.equal(
        indices.multiplicities(2, "cpu", torch.float64),
        torch.tensor([1, 2, 2, 2, 1, 2, 2, 1, 2, 1], dtype=torch.float64),
    )

