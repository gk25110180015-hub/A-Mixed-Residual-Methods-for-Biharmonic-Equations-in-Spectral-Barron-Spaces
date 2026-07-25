"""Balanced Sobol sampling for the hypercube and all of its faces."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _map_unit_cube(points: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * points


def sample_sobol_interior(
    n: int,
    dim: int,
    low: float,
    high: float,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    points = _map_unit_cube(engine.draw(n).to(dtype=dtype), low, high)
    return points.to(device=device)


def sample_near_boundary(
    n: int,
    dim: int,
    low: float,
    high: float,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
    min_distance: float = 1e-4,
    max_distance: float = 5e-2,
) -> torch.Tensor:
    base = sample_sobol_interior(n, dim, low, high, seed, "cpu", dtype)
    generator = torch.Generator(device="cpu").manual_seed(seed + 17)
    face_ids = torch.arange(n) % (2 * dim)
    face_ids = face_ids[torch.randperm(n, generator=generator)]
    distances = min_distance + (max_distance - min_distance) * torch.rand(
        n, generator=generator, dtype=dtype
    )
    coordinates = torch.div(face_ids, 2, rounding_mode="floor")
    upper = face_ids.remainder(2).bool()
    row = torch.arange(n)
    base[row, coordinates] = torch.where(
        upper, base.new_tensor(high) - distances, base.new_tensor(low) + distances
    )
    return base.to(device=device)


@dataclass
class BoundarySamples:
    points: torch.Tensor
    normals: torch.Tensor
    face_ids: torch.Tensor


def sample_balanced_boundary(
    n: int,
    dim: int,
    low: float,
    high: float,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> BoundarySamples:
    """Allocate counts as evenly as possible over all 2*d hypercube faces."""

    face_count = 2 * dim
    counts = [n // face_count + int(face < n % face_count) for face in range(face_count)]
    point_blocks, normal_blocks, id_blocks = [], [], []
    for face, count in enumerate(counts):
        if count == 0:
            continue
        coordinate, side = divmod(face, 2)
        if dim == 1:
            block = torch.empty((count, 1), dtype=dtype)
        else:
            engine = torch.quasirandom.SobolEngine(
                dim - 1, scramble=True, seed=seed + 101 * face
            )
            free = _map_unit_cube(engine.draw(count).to(dtype=dtype), low, high)
            block = torch.empty((count, dim), dtype=dtype)
            other = [axis for axis in range(dim) if axis != coordinate]
            block[:, other] = free
        block[:, coordinate] = low if side == 0 else high
        normals = torch.zeros_like(block)
        normals[:, coordinate] = -1.0 if side == 0 else 1.0
        point_blocks.append(block)
        normal_blocks.append(normals)
        id_blocks.append(torch.full((count,), face, dtype=torch.long))

    points = torch.cat(point_blocks, dim=0)
    normals = torch.cat(normal_blocks, dim=0)
    face_ids = torch.cat(id_blocks, dim=0)
    generator = torch.Generator(device="cpu").manual_seed(seed + 999)
    permutation = torch.randperm(n, generator=generator)
    return BoundarySamples(
        points=points[permutation].to(device=device),
        normals=normals[permutation].to(device=device),
        face_ids=face_ids[permutation].to(device=device),
    )


def make_training_points(config, device: torch.device | str) -> tuple[torch.Tensor, BoundarySamples]:
    dtype = config.torch_dtype
    fixed = sample_sobol_interior(
        config.n_interior_fixed,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed,
        device,
        dtype,
    )
    near = sample_near_boundary(
        config.n_interior_near_boundary,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed + 1,
        device,
        dtype,
    )
    adaptive_initial = sample_sobol_interior(
        config.n_interior_adaptive,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed + 2,
        device,
        dtype,
    )
    interior = torch.cat((fixed, near, adaptive_initial), dim=0)
    boundary = sample_balanced_boundary(
        config.n_boundary,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed + 3,
        device,
        dtype,
    )
    return interior, boundary

