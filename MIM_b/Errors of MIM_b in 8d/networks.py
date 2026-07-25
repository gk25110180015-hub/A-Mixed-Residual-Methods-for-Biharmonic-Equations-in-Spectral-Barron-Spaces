"""Single-hidden-layer ReLU^5 networks with closed-form input Jacobians."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from symmetric_indices import SymmetricIndices


class Relu5Network(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_width: int,
        domain_low: float,
        domain_high: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_width = hidden_width
        self.hidden = nn.Linear(input_dim, hidden_width, dtype=dtype)
        self.output = nn.Linear(hidden_width, output_dim, dtype=dtype)
        center = torch.full((input_dim,), 0.5 * (domain_low + domain_high), dtype=dtype)
        half_length = torch.full(
            (input_dim,), 0.5 * (domain_high - domain_low), dtype=dtype
        )
        self.register_buffer("center", center)
        self.register_buffer("inverse_half_length", half_length.reciprocal())
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            directions = torch.randn_like(self.hidden.weight)
            directions /= directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
            base_radii = torch.tensor(
                [0.5, 1.0, 2.0, 4.0],
                device=directions.device,
                dtype=directions.dtype,
            )
            group_ids = torch.arange(self.hidden_width, device=directions.device) * 4
            group_ids = torch.div(group_ids, self.hidden_width, rounding_mode="floor")
            radii = base_radii[group_ids.clamp_max(3)]
            self.hidden.weight.copy_(directions * radii[:, None])
            self.hidden.bias.uniform_(-1.5, 1.5)
            self.output.weight.normal_(mean=0.0, std=1e-4)
            self.output.bias.zero_()

    @staticmethod
    def activation(z: torch.Tensor) -> torch.Tensor:
        return F.relu(z).pow(5) / math.factorial(5)

    @staticmethod
    def activation_derivative(z: torch.Tensor) -> torch.Tensor:
        return F.relu(z).pow(4) / math.factorial(4)

    def normalized_input(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.center.to(dtype=x.dtype)) * self.inverse_half_length.to(
            dtype=x.dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(
            self.normalized_input(x),
            self.hidden.weight.to(dtype=x.dtype),
            self.hidden.bias.to(dtype=x.dtype),
        )
        return F.linear(
            self.activation(z),
            self.output.weight.to(dtype=x.dtype),
            self.output.bias.to(dtype=x.dtype),
        )

    def forward_with_jacobian(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return values [N,out] and explicit physical Jacobian [N,out,in]."""

        hidden_weight = self.hidden.weight.to(dtype=x.dtype)
        output_weight = self.output.weight.to(dtype=x.dtype)
        z = F.linear(
            self.normalized_input(x), hidden_weight, self.hidden.bias.to(dtype=x.dtype)
        )
        values = F.linear(
            self.activation(z), output_weight, self.output.bias.to(dtype=x.dtype)
        )
        derivative = self.activation_derivative(z)
        jacobian = torch.einsum(
            "oh,nh,hi->noi", output_weight, derivative, hidden_weight
        )
        jacobian = jacobian * self.inverse_half_length.to(dtype=x.dtype).view(1, 1, -1)
        return values, jacobian


class MIMbModel(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_width: int,
        domain_low: float,
        domain_high: float,
        dtype: torch.dtype,
        indices: SymmetricIndices | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.indices = indices or SymmetricIndices.build(dim)
        self.u_net = Relu5Network(dim, 1, hidden_width, domain_low, domain_high, dtype)
        self.p_net = Relu5Network(dim, dim, hidden_width, domain_low, domain_high, dtype)
        self.h_net = Relu5Network(
            dim, self.indices.n_pairs, hidden_width, domain_low, domain_high, dtype
        )
        self.t_net = Relu5Network(
            dim, self.indices.n_triples, hidden_width, domain_low, domain_high, dtype
        )

    def named_subnetworks(self) -> dict[str, Relu5Network]:
        return {"u": self.u_net, "p": self.p_net, "h": self.h_net, "t": self.t_net}

    def set_trainable(self, names: set[str]) -> None:
        for name, network in self.named_subnetworks().items():
            for parameter in network.parameters():
                parameter.requires_grad_(name in names)

    def hidden_weight_regularizer(self, soft_limit: float = 6.0) -> torch.Tensor:
        penalties = []
        for network in self.named_subnetworks().values():
            excess = (network.hidden.weight.norm(dim=1) - soft_limit).clamp_min(0.0)
            penalties.append(excess.square())
        return torch.cat(penalties).mean()
