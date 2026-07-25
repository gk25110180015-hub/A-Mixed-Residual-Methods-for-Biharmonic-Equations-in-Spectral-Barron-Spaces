"""Residual-adaptive replacement of the 1,500 adaptive interior points."""

from __future__ import annotations

import torch

from losses import LossScales
from mim_residuals import (
    biharmonic_from_dt,
    compute_mixed_residuals,
    pointwise_fourth_symmetry_rms,
)
from networks import MIMbModel
from geometry import ManufacturedBiharmonicProblem
from sampling import sample_sobol_interior
from symmetric_indices import SymmetricIndices


@torch.no_grad()
def residual_scores(
    model: MIMbModel,
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    points: torch.Tensor,
    scales: LossScales,
) -> torch.Tensor:
    residuals = compute_mixed_residuals(model, points, indices)
    assert residuals.r01 is not None
    assert residuals.r12 is not None
    assert residuals.r23 is not None
    assert residuals.dt is not None
    s1 = points.new_tensor(scales.s1)
    s2 = points.new_tensor(scales.s2)
    s3 = points.new_tensor(scales.s3)
    sf = points.new_tensor(scales.sf)
    s4 = points.new_tensor(scales.s4)
    r01 = residuals.r01.norm(dim=1) / (indices.dim**0.5 * s1)
    r12 = residuals.r12.flatten(1).norm(dim=1) / (indices.dim * s2)
    r23 = residuals.r23.flatten(1).norm(dim=1) / (
        (indices.n_pairs * indices.dim) ** 0.5 * s3
    )
    pde = (biharmonic_from_dt(residuals.dt, indices) - problem.forcing(points))
    pde = pde[:, 0].abs() / sf
    r4 = pointwise_fourth_symmetry_rms(residuals.dt, indices, s4)
    return 0.2 * r01 + 0.3 * r12 + 0.5 * r23 + 2.0 * pde + 0.5 * r4


@torch.no_grad()
def replace_adaptive_points(
    interior: torch.Tensor,
    model: MIMbModel,
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    scales: LossScales,
    config,
    refresh_index: int,
) -> torch.Tensor:
    if config.n_interior_adaptive == 0:
        return interior
    candidates = sample_sobol_interior(
        config.n_adaptive_candidates,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed + 10_000 + refresh_index,
        interior.device,
        interior.dtype,
    )
    scores = residual_scores(model, problem, indices, candidates, scales)
    selected = candidates[torch.topk(scores, k=config.n_interior_adaptive).indices]
    retained = interior[: config.n_interior - config.n_interior_adaptive]
    return torch.cat((retained, selected), dim=0)

