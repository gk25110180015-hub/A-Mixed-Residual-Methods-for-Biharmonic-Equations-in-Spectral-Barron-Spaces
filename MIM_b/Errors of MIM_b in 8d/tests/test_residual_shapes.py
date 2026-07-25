import torch

from mim_residuals import (
    biharmonic_from_dt,
    compute_mixed_residuals,
    fourth_symmetry_terms,
    symmetric_fourth_compressed,
)
from networks import MIMbModel
from symmetric_indices import SymmetricIndices


def test_all_mixed_residual_and_fourth_order_shapes():
    dim, sample_count = 4, 11
    indices = SymmetricIndices.build(dim)
    model = MIMbModel(dim, 16, -1.0, 1.0, torch.float64, indices)
    x = torch.rand(sample_count, dim, dtype=torch.float64) * 2.0 - 1.0
    residuals = compute_mixed_residuals(model, x, indices)
    assert residuals.r01.shape == (sample_count, dim)
    assert residuals.r12.shape == (sample_count, dim, dim)
    assert residuals.r23.shape == (sample_count, indices.n_pairs, dim)
    assert residuals.dt.shape == (sample_count, indices.n_triples, dim)
    assert fourth_symmetry_terms(residuals.dt, indices).shape == (
        sample_count,
        4,
        indices.n_quads,
    )
    assert symmetric_fourth_compressed(residuals.dt, indices).shape == (
        sample_count,
        indices.n_quads,
    )
    assert biharmonic_from_dt(residuals.dt, indices).shape == (sample_count, 1)

