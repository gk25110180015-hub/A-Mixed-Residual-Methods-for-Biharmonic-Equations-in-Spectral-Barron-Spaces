"""Central configuration for the full-batch MIMb biharmonic solver.

Edit the hyperparameter block below before launching an experiment.  In
particular, all sample counts are the total counts used in every optimizer
step; the training code does not create mini-batches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List

import torch


# =============================================================================
# PRIMARY HYPERPARAMETERS (keep these at the beginning of this file)
# =============================================================================
DIM = 8
N_INTERIOR = 8_000
N_BOUNDARY = 6_000
HIDDEN_WIDTH = 200

DOMAIN_LOW = -1.0
DOMAIN_HIGH = 1.0
BOUNDARY_TYPE = "clamped"
ACTIVATION_POWER = 5

# Every Adam/L-BFGS step uses all 8,000 interior and 6,000 boundary points.
FULL_BATCH_TRAINING = True
N_INTERIOR_FIXED = 6_000
N_INTERIOR_NEAR_BOUNDARY = 500
N_INTERIOR_ADAPTIVE = 1_500

DEVICE = "cuda"
PARAM_DTYPE = "float64"
SEED = 20260714

HARD_TIME_LIMIT_SECONDS = 7_800.0
LBFGS_END_SECONDS = 7_450.0
VALIDATION_INTERVAL_SECONDS = 300.0
ADAPTIVE_INTERVAL_SECONDS = 600.0

N_VALIDATION = 32_768
N_TEST = 131_072
N_ADAPTIVE_CANDIDATES = 16_384

GRAD_CLIP_NORM = 10.0
HIDDEN_WEIGHT_SOFT_LIMIT = 6.0
ADAM_BETAS = (0.9, 0.99)
WEIGHT_DECAY = 0.0
LBFGS_HISTORY_SIZE = 50
OUTPUT_DIR = "runs"


if N_INTERIOR_FIXED + N_INTERIOR_NEAR_BOUNDARY + N_INTERIOR_ADAPTIVE != N_INTERIOR:
    raise ValueError("The three interior point groups must add up to N_INTERIOR")
if FULL_BATCH_TRAINING is not True:
    raise ValueError("This project is intentionally configured for full-batch training")


@dataclass(frozen=True)
class LossWeights:
    l01: float = 0.0
    l12: float = 0.0
    l23: float = 0.0
    pde: float = 0.0
    symmetry4: float = 0.0
    boundary_value: float = 0.0
    boundary_derivative: float = 0.0
    regularizer: float = 1.0


@dataclass(frozen=True)
class StageConfig:
    name: str
    end_seconds: float
    max_steps: int
    learning_rates: Dict[str, float]
    weights: LossWeights
    pde_ramp_from: float | None = None


def default_adam_stages() -> List[StageConfig]:
    """Wall-clock staged training schedule from the project specification."""

    return [
        StageConfig(
            name="1A_UP",
            end_seconds=750.0,
            max_steps=100_000,
            learning_rates={"u": 8e-4, "p": 8e-4},
            weights=LossWeights(
                l01=10.0,
                boundary_value=100.0,
                boundary_derivative=20.0,
            ),
        ),
        StageConfig(
            name="1B_UPH",
            end_seconds=1_450.0,
            max_steps=100_000,
            learning_rates={"u": 2e-4, "p": 2e-4, "h": 8e-4},
            weights=LossWeights(
                l01=5.0,
                l12=5.0,
                boundary_value=100.0,
                boundary_derivative=20.0,
            ),
        ),
        StageConfig(
            name="1C_UPHT",
            end_seconds=2_250.0,
            max_steps=100_000,
            learning_rates={"u": 1e-4, "p": 1e-4, "h": 3e-4, "t": 6e-4},
            weights=LossWeights(
                l01=5.0,
                l12=5.0,
                l23=2.0,
                pde=1.0,
                boundary_value=100.0,
                boundary_derivative=20.0,
            ),
            pde_ramp_from=0.1,
        ),
        StageConfig(
            name="2_joint",
            end_seconds=4_300.0,
            max_steps=200_000,
            learning_rates={"u": 4e-4, "p": 4e-4, "h": 4e-4, "t": 4e-4},
            weights=LossWeights(
                l01=5.0,
                l12=5.0,
                l23=3.0,
                pde=5.0,
                symmetry4=0.1,
                boundary_value=100.0,
                boundary_derivative=30.0,
            ),
        ),
        StageConfig(
            name="3_high_order_refinement",
            end_seconds=6_100.0,
            max_steps=200_000,
            learning_rates={"u": 5e-5, "p": 5e-5, "h": 5e-5, "t": 5e-5},
            weights=LossWeights(
                l01=2.0,
                l12=3.0,
                l23=5.0,
                pde=20.0,
                symmetry4=1.0,
                boundary_value=200.0,
                boundary_derivative=50.0,
            ),
        ),
    ]


@dataclass
class Config:
    dim: int = DIM
    n_interior: int = N_INTERIOR
    n_boundary: int = N_BOUNDARY
    hidden_width: int = HIDDEN_WIDTH
    domain_low: float = DOMAIN_LOW
    domain_high: float = DOMAIN_HIGH
    boundary_type: str = BOUNDARY_TYPE
    activation_power: int = ACTIVATION_POWER
    full_batch_training: bool = FULL_BATCH_TRAINING
    n_interior_fixed: int = N_INTERIOR_FIXED
    n_interior_near_boundary: int = N_INTERIOR_NEAR_BOUNDARY
    n_interior_adaptive: int = N_INTERIOR_ADAPTIVE
    device: str = DEVICE
    param_dtype: str = PARAM_DTYPE
    seed: int = SEED
    hard_time_limit_seconds: float = HARD_TIME_LIMIT_SECONDS
    lbfgs_end_seconds: float = LBFGS_END_SECONDS
    validation_interval_seconds: float = VALIDATION_INTERVAL_SECONDS
    adaptive_interval_seconds: float = ADAPTIVE_INTERVAL_SECONDS
    n_validation: int = N_VALIDATION
    n_test: int = N_TEST
    n_adaptive_candidates: int = N_ADAPTIVE_CANDIDATES
    grad_clip_norm: float = GRAD_CLIP_NORM
    hidden_weight_soft_limit: float = HIDDEN_WEIGHT_SOFT_LIMIT
    adam_betas: tuple[float, float] = ADAM_BETAS
    weight_decay: float = WEIGHT_DECAY
    lbfgs_history_size: int = LBFGS_HISTORY_SIZE
    output_dir: str = OUTPUT_DIR
    use_adaptive_sampling: bool = True
    stages: List[StageConfig] = field(default_factory=default_adam_stages)

    @property
    def torch_dtype(self) -> torch.dtype:
        choices = {"float32": torch.float32, "float64": torch.float64}
        try:
            return choices[self.param_dtype]
        except KeyError as exc:
            raise ValueError(f"Unsupported param_dtype: {self.param_dtype}") from exc

    def validate(self) -> None:
        if self.dim < 1:
            raise ValueError("dim must be positive")
        if self.activation_power != 5:
            raise ValueError("The closed-form implementation currently requires ReLU^5")
        if self.domain_low >= self.domain_high:
            raise ValueError("domain_low must be smaller than domain_high")
        if self.boundary_type not in {"clamped", "navier"}:
            raise ValueError("boundary_type must be 'clamped' or 'navier'")
        groups = (
            self.n_interior_fixed
            + self.n_interior_near_boundary
            + self.n_interior_adaptive
        )
        if groups != self.n_interior:
            raise ValueError("Interior point group sizes do not sum to n_interior")
        if not self.full_batch_training:
            raise ValueError("Mini-batch training is disabled for this A100 configuration")

    def serializable_dict(self) -> dict:
        return asdict(self)


LBFGS_WEIGHTS = LossWeights(
    l01=2.0,
    l12=3.0,
    l23=5.0,
    pde=30.0,
    symmetry4=2.0,
    boundary_value=300.0,
    boundary_derivative=80.0,
)

