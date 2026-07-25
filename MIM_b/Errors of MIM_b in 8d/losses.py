"""Scale-normalized MIMb objective for clamped or Navier boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from config import LossWeights
from geometry import ManufacturedBiharmonicProblem
from mim_residuals import (
    biharmonic_from_dt,
    compute_mixed_residuals,
    fourth_symmetry_terms,
)
from networks import MIMbModel
from symmetric_indices import SymmetricIndices, compressed_weighted_squared_norm


@dataclass(frozen=True)
class LossScales:
    s0: float
    s1: float
    s2: float
    s3: float
    s4: float
    sf: float

    def tensor(self, name: str, reference: torch.Tensor) -> torch.Tensor:
        return reference.new_tensor(getattr(self, name))

    def as_dict(self) -> dict[str, float]:
        return {
            "s0": self.s0,
            "s1": self.s1,
            "s2": self.s2,
            "s3": self.s3,
            "s4": self.s4,
            "sf": self.sf,
        }


def _rms(values: torch.Tensor) -> float:
    return float(values.square().mean().sqrt().item())


@torch.no_grad()
def exact_loss_scales(
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    interior: torch.Tensor,
    boundary: torch.Tensor,
) -> LossScales:
    """Use known exact derivatives to fix all normalizers before training."""

    gradient = problem.exact_gradient(interior)
    hessian = problem.exact_hessian_compressed(interior)
    third = problem.exact_third_compressed(interior)
    fourth = problem.exact_fourth_compressed(interior)
    m2 = indices.multiplicities(2, interior.device, interior.dtype)
    m3 = indices.multiplicities(3, interior.device, interior.dtype)
    m4 = indices.multiplicities(4, interior.device, interior.dtype)

    def full_tensor_rms(values: torch.Tensor, multiplicity: torch.Tensor, order: int) -> float:
        squared = compressed_weighted_squared_norm(values, multiplicity).mean()
        return float((squared / (problem.dim**order)).sqrt().item())

    return LossScales(
        s0=max(_rms(problem.boundary_value(boundary)), 1.0),
        s1=max(_rms(gradient), 1e-4),
        s2=max(full_tensor_rms(hessian, m2, 2), 1e-4),
        s3=max(full_tensor_rms(third, m3, 3), 1e-4),
        s4=max(full_tensor_rms(fourth, m4, 4), 1e-4),
        sf=max(_rms(problem.forcing(interior)), 1e-6),
    )


@dataclass
class LossOutput:
    total: torch.Tensor
    components: dict[str, torch.Tensor]

    def detached_components(self) -> dict[str, float]:
        return {name: float(value.detach().item()) for name, value in self.components.items()}


def compute_loss(
    model: MIMbModel,
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    interior: torch.Tensor,
    boundary: torch.Tensor,
    normals: torch.Tensor,
    scales: LossScales,
    weights: LossWeights,
    boundary_type: str,
    hidden_weight_soft_limit: float = 6.0,
) -> LossOutput:
    need01 = weights.l01 != 0.0
    need12 = weights.l12 != 0.0
    need23 = weights.l23 != 0.0
    need_dt = weights.pde != 0.0 or weights.symmetry4 != 0.0
    residuals = compute_mixed_residuals(
        model,
        interior,
        indices,
        need01=need01,
        need12=need12,
        need23=need23,
        need_dt=need_dt,
    )

    components: dict[str, torch.Tensor] = {}
    if need01:
        assert residuals.r01 is not None
        components["l01"] = (residuals.r01 / scales.tensor("s1", interior)).square().mean()
    if need12:
        assert residuals.r12 is not None
        components["l12"] = (residuals.r12 / scales.tensor("s2", interior)).square().mean()
    if need23:
        assert residuals.r23 is not None
        components["l23"] = (residuals.r23 / scales.tensor("s3", interior)).square().mean()
    if need_dt:
        assert residuals.dt is not None
        if weights.pde != 0.0:
            pde_residual = biharmonic_from_dt(residuals.dt, indices) - problem.forcing(interior)
            components["pde"] = (pde_residual / scales.tensor("sf", interior)).square().mean()
        if weights.symmetry4 != 0.0:
            terms = fourth_symmetry_terms(residuals.dt, indices)
            deviations = terms - terms.mean(dim=1, keepdim=True)
            components["symmetry4"] = (
                deviations / scales.tensor("s4", interior)
            ).square().mean()

    if weights.boundary_value != 0.0:
        u_boundary = model.u_net(boundary)
        target_u = problem.boundary_value(boundary)
        components["boundary_value"] = (
            (u_boundary - target_u) / scales.tensor("s0", boundary)
        ).square().mean()

    if weights.boundary_derivative != 0.0:
        if boundary_type == "clamped":
            p_boundary = model.p_net(boundary)
            predicted = (p_boundary * normals).sum(dim=1, keepdim=True)
            target = problem.boundary_normal_derivative(boundary, normals)
            scale_name = "s1"
        elif boundary_type == "navier":
            h_boundary = model.h_net(boundary)
            diagonal = torch.tensor(
                [indices.pair_to_index[(i, i)] for i in range(indices.dim)],
                device=boundary.device,
                dtype=torch.long,
            )
            predicted = h_boundary[:, diagonal].sum(dim=1, keepdim=True)
            target = problem.boundary_laplacian(boundary)
            scale_name = "s2"
        else:
            raise ValueError(f"Unsupported boundary type: {boundary_type}")
        components["boundary_derivative"] = (
            (predicted - target) / scales.tensor(scale_name, boundary)
        ).square().mean()

    if weights.regularizer != 0.0:
        components["regularizer"] = model.hidden_weight_regularizer(
            hidden_weight_soft_limit
        )

    coefficient = {
        "l01": weights.l01,
        "l12": weights.l12,
        "l23": weights.l23,
        "pde": weights.pde,
        "symmetry4": weights.symmetry4,
        "boundary_value": weights.boundary_value,
        "boundary_derivative": weights.boundary_derivative,
        "regularizer": weights.regularizer,
    }
    if not components:
        raise ValueError("At least one loss weight must be non-zero")
    total = sum(coefficient[name] * value for name, value in components.items())
    components["total"] = total
    return LossOutput(total=total, components=components)

