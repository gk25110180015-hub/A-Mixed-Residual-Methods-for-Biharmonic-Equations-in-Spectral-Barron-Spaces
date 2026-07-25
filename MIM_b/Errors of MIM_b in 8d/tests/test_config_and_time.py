import time

from config import Config
from time_budget import TimeBudget


def test_a100_configuration_is_full_batch():
    config = Config()
    config.validate()
    assert config.dim == 8
    assert config.hidden_width == 200
    assert config.n_interior == 8000
    assert config.n_boundary == 6000
    assert config.full_batch_training
    assert config.n_interior_fixed + config.n_interior_near_boundary + config.n_interior_adaptive == 8000


def test_time_budget_hard_stop_and_resume_offset():
    budget = TimeBudget(hard_limit_seconds=10.0, elapsed_offset_seconds=9.99)
    time.sleep(0.02)
    assert budget.expired()
    assert budget.remaining == 0.0

