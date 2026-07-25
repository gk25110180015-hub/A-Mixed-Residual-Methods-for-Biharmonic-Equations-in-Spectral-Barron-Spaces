"""Manufactured biharmonic problem on the hypercube [-1,1]^d."""

from __future__ import annotations

import math

import torch

from symmetric_indices import SymmetricIndices


class ManufacturedBiharmonicProblem:
    r"""Problem shown in the supplied figure.

    u(x) = sum_k sin(pi*x_k/2),
    Delta^2 u = (pi^4/16) sum_k sin(pi*x_k/2),
    u = u_exact and d_n u = 0 on the boundary of [-1,1]^d.
    """

    def __init__(self, dim: int, indices: SymmetricIndices | None = None) -> None:
        self.dim = dim
        self.indices = indices or SymmetricIndices.build(dim)
        self.frequency = math.pi / 2.0

    def exact_u(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.frequency * x).sum(dim=-1, keepdim=True)

    def forcing(self, x: torch.Tensor) -> torch.Tensor:
        return self.frequency**4 * self.exact_u(x)

    def exact_gradient(self, x: torch.Tensor) -> torch.Tensor:
        return self.frequency * torch.cos(self.frequency * x)

    def exact_hessian_compressed(self, x: torch.Tensor) -> torch.Tensor:
        result = x.new_zeros((x.shape[0], self.indices.n_pairs))
        diagonal = -(self.frequency**2) * torch.sin(self.frequency * x)
        for coordinate in range(self.dim):
            result[:, self.indices.pair_to_index[(coordinate, coordinate)]] = diagonal[
                :, coordinate
            ]
        return result

    def exact_third_compressed(self, x: torch.Tensor) -> torch.Tensor:
        result = x.new_zeros((x.shape[0], self.indices.n_triples))
        diagonal = -(self.frequency**3) * torch.cos(self.frequency * x)
        for coordinate in range(self.dim):
            index = (coordinate, coordinate, coordinate)
            result[:, self.indices.triple_to_index[index]] = diagonal[:, coordinate]
        return result

    def exact_fourth_compressed(self, x: torch.Tensor) -> torch.Tensor:
        result = x.new_zeros((x.shape[0], self.indices.n_quads))
        diagonal = self.frequency**4 * torch.sin(self.frequency * x)
        for coordinate in range(self.dim):
            index = (coordinate, coordinate, coordinate, coordinate)
            result[:, self.indices.quad_to_index[index]] = diagonal[:, coordinate]
        return result

    def boundary_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.exact_u(x)

    def boundary_normal_derivative(
        self, x: torch.Tensor, outward_normal: torch.Tensor
    ) -> torch.Tensor:
        # cos(pi*x_i/2) vanishes on the active face. Returning an exact zero
        # avoids injecting round-off-sized boundary data into the loss.
        del outward_normal
        return x.new_zeros((x.shape[0], 1))

    def boundary_laplacian(self, x: torch.Tensor) -> torch.Tensor:
        return -(self.frequency**2) * self.exact_u(x)


def assert_boundary_points(
    x: torch.Tensor, low: float = -1.0, high: float = 1.0, atol: float = 1e-12
) -> None:
    on_face = torch.isclose(x, x.new_tensor(low), atol=atol, rtol=0.0) | torch.isclose(
        x, x.new_tensor(high), atol=atol, rtol=0.0
    )
    if not torch.all(on_face.any(dim=1)):
        raise ValueError("Every boundary sample must lie on at least one hypercube face")

