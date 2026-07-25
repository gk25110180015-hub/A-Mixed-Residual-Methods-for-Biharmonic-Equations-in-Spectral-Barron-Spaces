"""First-order MIMb residuals and derivative-tensor contractions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from networks import MIMbModel
from symmetric_indices import SymmetricIndices


@dataclass
class MixedResiduals:
    r01: torch.Tensor | None = None
    r12: torch.Tensor | None = None
    r23: torch.Tensor | None = None
    dt: torch.Tensor | None = None


def compute_mixed_residuals(
    model: MIMbModel,
    x: torch.Tensor,
    indices: SymmetricIndices,
    need01: bool = True,
    need12: bool = True,
    need23: bool = True,
    need_dt: bool = True,
) -> MixedResiduals:
    result = MixedResiduals()

    if need01:
        _, du = model.u_net.forward_with_jacobian(x)
        p = model.p_net(x)
        result.r01 = p - du[:, 0, :]

    if need12:
        _, dp = model.p_net.forward_with_jacobian(x)
        h = model.h_net(x)
        pair_matrix = indices.pair_matrix(x.device)
        result.r12 = h[:, pair_matrix] - dp

    if need23:
        _, dh = model.h_net.forward_with_jacobian(x)
        t = model.t_net(x)
        triple_matrix = indices.triple_from_pair_matrix(x.device)
        result.r23 = t[:, triple_matrix] - dh

    if need_dt:
        _, result.dt = model.t_net.forward_with_jacobian(x)
    return result


def fourth_symmetry_terms(
    dt: torch.Tensor, indices: SymmetricIndices
) -> torch.Tensor:
    """Return the four candidates [N,4,n_quads] for each symmetric D4 entry."""

    triple_rows, derivative_cols = indices.fourth_symmetry_gather(dt.device)
    return dt[:, triple_rows, derivative_cols]


def symmetric_fourth_compressed(
    dt: torch.Tensor, indices: SymmetricIndices
) -> torch.Tensor:
    return fourth_symmetry_terms(dt, indices).mean(dim=1)


def laplacian_from_h(h: torch.Tensor, indices: SymmetricIndices) -> torch.Tensor:
    """Compute Delta u from a compressed symmetric Hessian."""

    diagonal = torch.tensor(
        [indices.pair_to_index[(i, i)] for i in range(indices.dim)],
        dtype=torch.long,
        device=h.device,
    )
    return h[:, diagonal].sum(dim=1, keepdim=True)


def gradient_laplacian_from_t(
    t: torch.Tensor, indices: SymmetricIndices
) -> torch.Tensor:
    """Compute grad(Delta u)_j = sum_i D^3u_iij from compressed D3u."""

    contraction = torch.tensor(
        [
            [indices.triple_to_index[tuple(sorted((i, i, j)))] for i in range(indices.dim)]
            for j in range(indices.dim)
        ],
        dtype=torch.long,
        device=t.device,
    )
    return t[:, contraction].sum(dim=-1)


def biharmonic_from_dt(dt: torch.Tensor, indices: SymmetricIndices) -> torch.Tensor:
    """Compute sum_ij Qhat_iijj using the symmetrized fourth derivative."""

    r1, c1, r2, c2 = indices.biharmonic_gather(dt.device)
    contracted = 0.5 * (dt[:, r1, c1] + dt[:, r2, c2])
    return contracted.sum(dim=1, keepdim=True)


def pointwise_fourth_symmetry_rms(
    dt: torch.Tensor, indices: SymmetricIndices, scale: torch.Tensor
) -> torch.Tensor:
    terms = fourth_symmetry_terms(dt, indices)
    deviations = (terms - terms.mean(dim=1, keepdim=True)) / scale
    return deviations.square().mean(dim=(1, 2)).sqrt()
