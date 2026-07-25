"""Full-tensor and contracted-operator relative L2 errors."""

from __future__ import annotations

import math

import torch

from geometry import ManufacturedBiharmonicProblem
from mim_residuals import (
    biharmonic_from_dt,
    gradient_laplacian_from_t,
    laplacian_from_h,
    symmetric_fourth_compressed,
)
from networks import MIMbModel
from symmetric_indices import SymmetricIndices, compressed_weighted_squared_norm


TARGETS = {"e0": 1e-5, "e1": 1e-3, "e2": 1e-3, "e3": 1e-2, "e4": 1e-4}
TRAINING_TARGETS = {"e0": 8e-6, "e1": 8e-4, "e2": 8e-4, "e3": 8e-3, "e4": 8e-5}
OPERATOR_METRICS = (
    "u_relative_l2",
    "nabla_u_relative_l2",
    "laplace_u_relative_l2",
    "nabla_laplace_u_relative_l2",
    "laplace2_u_relative_l2",
)


def _relative_from_sums(error_sum: torch.Tensor, exact_sum: torch.Tensor) -> float:
    epsilon = torch.finfo(error_sum.dtype).eps
    return float(torch.sqrt(error_sum / exact_sum.clamp_min(epsilon)).item())


@torch.no_grad()
def evaluate_metrics(
    model: MIMbModel,
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    points: torch.Tensor,
) -> dict[str, float]:
    """Evaluate all samples at once in float64, as required by the project."""

    if points.dtype != torch.float64:
        raise ValueError("Final derivative metrics must be evaluated in float64")
    u = model.u_net(points)
    p = model.p_net(points)
    h = model.h_net(points)
    t = model.t_net(points)
    _, dt = model.t_net.forward_with_jacobian(points)

    exact_u = problem.exact_u(points)
    exact_p = problem.exact_gradient(points)
    exact_h = problem.exact_hessian_compressed(points)
    exact_t = problem.exact_third_compressed(points)
    exact_q = problem.exact_fourth_compressed(points)
    predicted_q = symmetric_fourth_compressed(dt, indices)

    m2 = indices.multiplicities(2, points.device, points.dtype)
    m3 = indices.multiplicities(3, points.device, points.dtype)
    m4 = indices.multiplicities(4, points.device, points.dtype)

    result = {
        "e0": _relative_from_sums((u - exact_u).square().sum(), exact_u.square().sum()),
        "e1": _relative_from_sums((p - exact_p).square().sum(), exact_p.square().sum()),
        "e2": _relative_from_sums(
            compressed_weighted_squared_norm(h - exact_h, m2).sum(),
            compressed_weighted_squared_norm(exact_h, m2).sum(),
        ),
        "e3": _relative_from_sums(
            compressed_weighted_squared_norm(t - exact_t, m3).sum(),
            compressed_weighted_squared_norm(exact_t, m3).sum(),
        ),
        "e4": _relative_from_sums(
            compressed_weighted_squared_norm(predicted_q - exact_q, m4).sum(),
            compressed_weighted_squared_norm(exact_q, m4).sum(),
        ),
    }

    predicted_laplacian = laplacian_from_h(h, indices)
    exact_laplacian = laplacian_from_h(exact_h, indices)
    predicted_gradient_laplacian = gradient_laplacian_from_t(t, indices)
    exact_gradient_laplacian = gradient_laplacian_from_t(exact_t, indices)
    predicted_biharmonic = biharmonic_from_dt(dt, indices)
    exact_biharmonic = problem.forcing(points)
    biharmonic_relative_l2 = _relative_from_sums(
        (predicted_biharmonic - exact_biharmonic).square().sum(),
        exact_biharmonic.square().sum(),
    )
    result.update(
        {
            # These first two intentionally duplicate e0 and e1 numerically.  They
            # are named explicitly so the five requested physical quantities can
            # be consumed as one stable result group.
            "u_relative_l2": result["e0"],
            "nabla_u_relative_l2": result["e1"],
            "laplace_u_relative_l2": _relative_from_sums(
                (predicted_laplacian - exact_laplacian).square().sum(),
                exact_laplacian.square().sum(),
            ),
            "nabla_laplace_u_relative_l2": _relative_from_sums(
                (predicted_gradient_laplacian - exact_gradient_laplacian)
                .square()
                .sum(),
                exact_gradient_laplacian.square().sum(),
            ),
            "laplace2_u_relative_l2": biharmonic_relative_l2,
            # Preserve the original public name for existing reports/readers.
            "e_biharmonic": biharmonic_relative_l2,
        }
    )
    result["validation_score"] = max(result[name] / TARGETS[name] for name in TARGETS)
    return result


def meets_training_targets(metrics: dict[str, float]) -> bool:
    return all(metrics[name] <= threshold for name, threshold in TRAINING_TARGETS.items())
