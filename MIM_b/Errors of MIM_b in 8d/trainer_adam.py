"""Full-batch staged AdamW training."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import torch

from config import StageConfig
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
class AdamStageResult:
    interior: torch.Tensor
    global_step: int
    optimizer: torch.optim.Optimizer | None
    stopped_early: bool


def run_adam_stage(
    model: MIMbModel,
    problem: ManufacturedBiharmonicProblem,
    indices: SymmetricIndices,
    interior: torch.Tensor,
    boundary: torch.Tensor,
    normals: torch.Tensor,
    scales: LossScales,
    config,
    stage: StageConfig,
    budget: TimeBudget,
    global_step: int,
    event_callback: EventCallback,
    optimizer_state: dict | None = None,
    stage_start_seconds: float = 0.0,
) -> AdamStageResult:
    if budget.reached(stage.end_seconds):
        return AdamStageResult(interior, global_step, None, False)

    trainable_names = set(stage.learning_rates)
    model.set_trainable(trainable_names)
    parameter_groups = [
        {
            "params": list(model.named_subnetworks()[name].parameters()),
            "lr": learning_rate,
            "network_name": name,
            "initial_lr": learning_rate,
        }
        for name, learning_rate in stage.learning_rates.items()
    ]
    optimizer = torch.optim.AdamW(
        parameter_groups,
        betas=config.adam_betas,
        weight_decay=config.weight_decay,
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    stage_duration = max(stage.end_seconds - stage_start_seconds, 1e-9)
    stopped_early = False

    for _ in range(stage.max_steps):
        if budget.reached(stage.end_seconds):
            break
        fraction = min(
            max((budget.elapsed - stage_start_seconds) / stage_duration, 0.0), 1.0
        )
        weights = stage.weights
        if stage.pde_ramp_from is not None:
            current_pde = stage.pde_ramp_from + fraction * (
                stage.weights.pde - stage.pde_ramp_from
            )
            weights = replace(stage.weights, pde=current_pde)
        if stage.name == "2_joint":
            factor = 1.0 - 0.8 * fraction
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * factor

        optimizer.zero_grad(set_to_none=True)
        output = compute_loss(
            model,
            problem,
            indices,
            interior,
            boundary,
            normals,
            scales,
            weights,
            config.boundary_type,
            config.hidden_weight_soft_limit,
        )
        output.total.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            config.grad_clip_norm,
        )
        optimizer.step()
        global_step += 1
        detached_components = output.detached_components()
        del output
        interior, stopped_early = event_callback(
            stage.name,
            global_step,
            optimizer,
            interior,
            detached_components,
        )
        if stopped_early or budget.expired():
            break

    return AdamStageResult(interior, global_step, optimizer, stopped_early)
