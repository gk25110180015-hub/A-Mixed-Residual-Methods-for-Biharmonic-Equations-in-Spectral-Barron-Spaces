"""Stable compressed index maps for symmetric derivative tensors."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Dict, Iterable, Sequence, Tuple

import torch


Index = Tuple[int, ...]


def _multiplicity(index: Sequence[int]) -> int:
    result = math.factorial(len(index))
    for count in Counter(index).values():
        result //= math.factorial(count)
    return result


@dataclass(frozen=True)
class SymmetricIndices:
    dim: int
    pairs: Tuple[Index, ...]
    triples: Tuple[Index, ...]
    quads: Tuple[Index, ...]
    pair_to_index: Dict[Index, int]
    triple_to_index: Dict[Index, int]
    quad_to_index: Dict[Index, int]

    @classmethod
    def build(cls, dim: int) -> "SymmetricIndices":
        if dim < 1:
            raise ValueError("dim must be positive")
        pairs = tuple(combinations_with_replacement(range(dim), 2))
        triples = tuple(combinations_with_replacement(range(dim), 3))
        quads = tuple(combinations_with_replacement(range(dim), 4))
        return cls(
            dim=dim,
            pairs=pairs,
            triples=triples,
            quads=quads,
            pair_to_index={x: i for i, x in enumerate(pairs)},
            triple_to_index={x: i for i, x in enumerate(triples)},
            quad_to_index={x: i for i, x in enumerate(quads)},
        )

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    @property
    def n_triples(self) -> int:
        return len(self.triples)

    @property
    def n_quads(self) -> int:
        return len(self.quads)

    def pair_matrix(self, device: torch.device | str) -> torch.Tensor:
        return torch.tensor(
            [[self.pair_to_index[tuple(sorted((i, j)))] for j in range(self.dim)]
             for i in range(self.dim)],
            dtype=torch.long,
            device=device,
        )

    def triple_from_pair_matrix(self, device: torch.device | str) -> torch.Tensor:
        return torch.tensor(
            [[self.triple_to_index[tuple(sorted((*pair, k)))] for k in range(self.dim)]
             for pair in self.pairs],
            dtype=torch.long,
            device=device,
        )

    def fourth_symmetry_gather(
        self, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [4,n_quads] indices selecting the four symmetry terms."""

        triple_rows = []
        derivative_cols = []
        for i, j, k, ell in self.quads:
            terms = (
                ((i, j, k), ell),
                ((i, j, ell), k),
                ((i, k, ell), j),
                ((j, k, ell), i),
            )
            triple_rows.append(
                [self.triple_to_index[tuple(sorted(triple))] for triple, _ in terms]
            )
            derivative_cols.append([coordinate for _, coordinate in terms])
        return (
            torch.tensor(triple_rows, dtype=torch.long, device=device).T.contiguous(),
            torch.tensor(derivative_cols, dtype=torch.long, device=device).T.contiguous(),
        )

    def biharmonic_gather(
        self, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Indices for 0.5*(d_j T_iij + d_i T_ijj), for all ordered i,j."""

        first_rows, first_cols, second_rows, second_cols = [], [], [], []
        for i in range(self.dim):
            for j in range(self.dim):
                first_rows.append(self.triple_to_index[tuple(sorted((i, i, j)))])
                first_cols.append(j)
                second_rows.append(self.triple_to_index[tuple(sorted((i, j, j)))])
                second_cols.append(i)
        return tuple(
            torch.tensor(values, dtype=torch.long, device=device)
            for values in (first_rows, first_cols, second_rows, second_cols)
        )

    def multiplicities(
        self, order: int, device: torch.device | str, dtype: torch.dtype
    ) -> torch.Tensor:
        collection: Iterable[Index]
        if order == 2:
            collection = self.pairs
        elif order == 3:
            collection = self.triples
        elif order == 4:
            collection = self.quads
        else:
            raise ValueError("Only orders 2, 3 and 4 are compressed")
        return torch.tensor(
            [_multiplicity(index) for index in collection],
            device=device,
            dtype=dtype,
        )


def compressed_weighted_squared_norm(
    values: torch.Tensor, multiplicities: torch.Tensor
) -> torch.Tensor:
    """Per-point squared Frobenius norm of a compressed symmetric tensor."""

    return (values.square() * multiplicities).sum(dim=-1)

