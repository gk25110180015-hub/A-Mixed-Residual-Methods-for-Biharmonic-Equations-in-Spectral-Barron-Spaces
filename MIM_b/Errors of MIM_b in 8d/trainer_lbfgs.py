"""Full-data L-BFGS refinement (no mini-batches or closure chunks)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from config import LBFGS_WEIGHTS
from geometry import ManufacturedBiharmonicProblem
from losses import LossScales, compute_loss
from networks import MIMbModel
from symmetric_indices import SymmetricIndices
from time_budget import TimeBudget


EventCallback = Callable[
    [str, int, torch.optim.Optimizer, torch.Tensor, dict[str, float]],
    tuple[torch.Tensor, bool],
]


@dataclass
class LBFGSResult:
    interior: torch.Tensor
    global_step: int
    optimizer: torch.optim.Optimizer
    stopped_early: bool


def run_lbfgs(
    model: MIMbModel,
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    interior: torch.Tensor,
    boundary: torch.Tensor,
    normals: torch.Tensor,
    scales: LossScales,
    config,
    budget: TimeBudget,
    global_step: int,
    event_callback: EventCallback,
    optimizer_state: dict | None = None,
) -> LBFGSResult:
    model.set_trainable({"u", "p", "h", "t"})
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=1,
        max_eval=5,
        history_size=config.lbfgs_history_size,
        line_search_fn="strong_wolfe",
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    last_components: dict[str, float] = {}
    stopped_early = False

    while not budget.reached(config.lbfgs_end_seconds):
        def closure() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            output = compute_loss(
                model,
                problem,
                indices,
                interior,
                boundary,
                normals,
                scales,
                LBFGS_WEIGHTS,
                config.boundary_type,
                config.hidden_weight_soft_limit,
            )
            output.total.backward()
            last_components.clear()
            last_components.update(output.detached_components())
            return output.total

        optimizer.step(closure)
        global_step += 1
        interior, stopped_early = event_callback(
            "4_LBFGS", global_step, optimizer, interior, last_components
        )
        if stopped_early or budget.expired():
            break
    return LBFGSResult(interior, global_step, optimizer, stopped_early)
