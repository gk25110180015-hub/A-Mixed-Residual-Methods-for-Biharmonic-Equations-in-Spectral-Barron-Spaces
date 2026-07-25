from __future__ import annotations


import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"




import argparse
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from adaptive_sampling import replace_adaptive_points
from checkpoints import (
    append_jsonl,
    load_model_checkpoint,
    restore_rng_state,
    save_checkpoint,
    write_json,
)
from config import Config
from geometry import ManufacturedBiharmonicProblem, assert_boundary_points
from losses import LossScales, exact_loss_scales
from metrics import OPERATOR_METRICS, TARGETS, evaluate_metrics, meets_training_targets
from networks import MIMbModel
from sampling import BoundarySamples, make_training_points, sample_sobol_interior
from symmetric_indices import SymmetricIndices
from time_budget import TimeBudget
from trainer_adam import run_adam_stage
from trainer_lbfgs import run_lbfgs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume model/data/RNG/optimizer state from a checkpoint",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Output directory name (default: current timestamp)",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    config = Config()
    config.validate()
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by config.py. Run this training entry point on the A100 server; "
            "the unit tests remain CPU-compatible."
        )
    device = torch.device(config.device)
    seed_everything(config.seed)

    indices = SymmetricIndices.build(config.dim)
    problem = ManufacturedBiharmonicProblem(config.dim, indices)
    model = MIMbModel(
        config.dim,
        config.hidden_width,
        config.domain_low,
        config.domain_high,
        config.torch_dtype,
        indices,
    ).to(device)

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(config.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    current_config_dict = config.serializable_dict()
    write_json(run_dir / "config.json", current_config_dict)

    resume_optimizer_state = None
    resume_stage_name = None
    if args.resume is None:
        interior, boundary_samples = make_training_points(config, device)
        scales = exact_loss_scales(
            problem, indices, interior, boundary_samples.points
        )
        elapsed_offset = 0.0
        global_step = 0
        best_score = float("inf")
        last_metrics: dict[str, float] = {}
    else:
        payload = load_model_checkpoint(args.resume, model, device)
        saved_config = payload["config"]
        for key in (
            "dim",
            "n_interior",
            "n_boundary",
            "hidden_width",
            "domain_low",
            "domain_high",
            "boundary_type",
            "param_dtype",
        ):
            if saved_config[key] != current_config_dict[key]:
                raise ValueError(
                    f"Resume checkpoint uses {key}={saved_config[key]!r}, but config.py "
                    f"currently specifies {current_config_dict[key]!r}"
                )
        interior = payload["interior"].to(device=device, dtype=config.torch_dtype)
        boundary_samples = BoundarySamples(
            points=payload["boundary"].to(device=device, dtype=config.torch_dtype),
            normals=payload["normals"].to(device=device, dtype=config.torch_dtype),
            face_ids=torch.empty(0, dtype=torch.long, device=device),
        )
        scales = LossScales(**payload["scales"])
        elapsed_offset = float(payload["elapsed_seconds"])
        global_step = int(payload["global_step"])
        last_metrics = payload.get("metrics", {})
        best_score = float(last_metrics.get("validation_score", float("inf")))
        resume_optimizer_state = payload.get("optimizer")
        resume_stage_name = payload.get("stage_name")
        restore_rng_state(payload["rng_state"])

    if interior.shape != (config.n_interior, config.dim):
        raise ValueError(f"Unexpected interior shape: {tuple(interior.shape)}")
    if boundary_samples.points.shape != (config.n_boundary, config.dim):
        raise ValueError(f"Unexpected boundary shape: {tuple(boundary_samples.points.shape)}")
    assert_boundary_points(
        boundary_samples.points, config.domain_low, config.domain_high
    )

    validation_points = sample_sobol_interior(
        config.n_validation,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed + 20_000,
        device,
        torch.float64,
    )
    budget = TimeBudget(config.hard_time_limit_seconds, elapsed_offset)
    next_validation = (
        (int(budget.elapsed // config.validation_interval_seconds) + 1)
        * config.validation_interval_seconds
    )
    next_adaptive = (
        (int(budget.elapsed // config.adaptive_interval_seconds) + 1)
        * config.adaptive_interval_seconds
    )
    last_log_time = budget.elapsed
    adaptive_refresh_index = int(budget.elapsed // config.adaptive_interval_seconds)
    consecutive_target_hits = 0
    stop_requested = False
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    if args.resume is not None:
        previous_best_path = args.resume.parent / "best.pt"
        if previous_best_path.exists() and previous_best_path.resolve() != best_path.resolve():
            shutil.copy2(previous_best_path, best_path)
            previous_best = torch.load(
                previous_best_path, map_location="cpu", weights_only=False
            )
            best_score = min(
                best_score,
                float(previous_best.get("metrics", {}).get("validation_score", float("inf"))),
            )

    def event_callback(stage_name, step, optimizer, current_interior, loss_values):
        nonlocal next_validation, next_adaptive, last_log_time
        nonlocal adaptive_refresh_index, consecutive_target_hits
        nonlocal best_score, last_metrics, stop_requested

        elapsed = budget.elapsed
        if elapsed - last_log_time >= 30.0 or step % 25 == 0:
            row = {
                "kind": "train",
                "elapsed_seconds": elapsed,
                "stage": stage_name,
                "step": step,
                **loss_values,
            }
            append_jsonl(run_dir / "history.jsonl", row)
            total = loss_values.get("total", float("nan"))
            print(f"[{elapsed:8.1f}s] {stage_name:>24s} step={step:7d} loss={total:.6e}")
            last_log_time = elapsed

        adaptive_stages = {"1C_UPHT", "2_joint", "3_high_order_refinement"}
        if (
            config.use_adaptive_sampling
            and stage_name in adaptive_stages
            and elapsed >= next_adaptive
            and not budget.reached(config.lbfgs_end_seconds)
        ):
            current_interior = replace_adaptive_points(
                current_interior,
                model,
                problem,
                indices,
                scales,
                config,
                adaptive_refresh_index,
            )
            adaptive_refresh_index += 1
            while next_adaptive <= budget.elapsed:
                next_adaptive += config.adaptive_interval_seconds

        if elapsed >= next_validation:
            last_metrics = evaluate_metrics(model, problem, indices, validation_points)
            metrics_row = {
                "kind": "validation",
                "elapsed_seconds": budget.elapsed,
                "stage": stage_name,
                "step": step,
                **last_metrics,
            }
            append_jsonl(run_dir / "history.jsonl", metrics_row)
            print(
                "validation "
                + " ".join(f"{name}={last_metrics[name]:.3e}" for name in TARGETS)
            )
            save_checkpoint(
                latest_path,
                model,
                config,
                scales,
                current_interior,
                boundary_samples.points,
                boundary_samples.normals,
                budget.elapsed,
                step,
                stage_name,
                last_metrics,
                optimizer,
            )
            if last_metrics["validation_score"] < best_score:
                best_score = last_metrics["validation_score"]
                save_checkpoint(
                    best_path,
                    model,
                    config,
                    scales,
                    current_interior,
                    boundary_samples.points,
                    boundary_samples.normals,
                    budget.elapsed,
                    step,
                    stage_name,
                    last_metrics,
                    optimizer,
                )
            if meets_training_targets(last_metrics):
                consecutive_target_hits += 1
            else:
                consecutive_target_hits = 0
            stop_requested = consecutive_target_hits >= 3
            while next_validation <= budget.elapsed:
                next_validation += config.validation_interval_seconds
        return current_interior, stop_requested

    stage_start_seconds = 0.0
    for stage in config.stages:
        state_for_stage = (
            resume_optimizer_state if resume_stage_name == stage.name else None
        )
        result = run_adam_stage(
            model,
            problem,
            indices,
            interior,
            boundary_samples.points,
            boundary_samples.normals,
            scales,
            config,
            stage,
            budget,
            global_step,
            event_callback,
            optimizer_state=state_for_stage,
            stage_start_seconds=stage_start_seconds,
        )
        if state_for_stage is not None:
            resume_optimizer_state = None
        interior, global_step = result.interior, result.global_step
        if result.optimizer is not None:
            save_checkpoint(
                run_dir / f"stage_{stage.name}.pt",
                model,
                config,
                scales,
                interior,
                boundary_samples.points,
                boundary_samples.normals,
                budget.elapsed,
                global_step,
                stage.name,
                last_metrics,
                result.optimizer,
            )
        if result.stopped_early or budget.expired():
            stop_requested = result.stopped_early
            break
        stage_start_seconds = stage.end_seconds

    if not stop_requested and not budget.reached(config.lbfgs_end_seconds):
        lbfgs_state = resume_optimizer_state if resume_stage_name == "4_LBFGS" else None
        result_lbfgs = run_lbfgs(
            model,
            problem,
            indices,
            interior,
            boundary_samples.points,
            boundary_samples.normals,
            scales,
            config,
            budget,
            global_step,
            event_callback,
            optimizer_state=lbfgs_state,
        )
        interior, global_step = result_lbfgs.interior, result_lbfgs.global_step
        save_checkpoint(
            run_dir / "stage_4_LBFGS.pt",
            model,
            config,
            scales,
            interior,
            boundary_samples.points,
            boundary_samples.normals,
            budget.elapsed,
            global_step,
            "4_LBFGS",
            last_metrics,
            result_lbfgs.optimizer,
        )

    # Freeze the training duration before final checkpoint selection and test-set
    # evaluation so metric/reporting overhead is not counted as training time.
    total_training_time_seconds = budget.elapsed

    # The best validation model, rather than the last optimizer iterate, is tested.
    if best_path.exists():
        best_payload = load_model_checkpoint(best_path, model, device)
        last_metrics = best_payload.get("metrics", last_metrics)
    elif not budget.expired():
        last_metrics = evaluate_metrics(model, problem, indices, validation_points)

    test_points = sample_sobol_interior(
        config.n_test,
        config.dim,
        config.domain_low,
        config.domain_high,
        config.seed + 30_000,
        device,
        torch.float64,
    )
    test_metrics = evaluate_metrics(model, problem, indices, test_points)
    save_checkpoint(
        run_dir / "final.pt",
        model,
        config,
        scales,
        interior,
        boundary_samples.points,
        boundary_samples.normals,
        total_training_time_seconds,
        global_step,
        "final",
        test_metrics,
        None,
    )
    final_results = {
        **{name: test_metrics[name] for name in TARGETS},
        **{name: test_metrics[name] for name in OPERATOR_METRICS},
        "total_training_time_seconds": total_training_time_seconds,
    }
    report = {
        "validation_metrics_of_selected_model": last_metrics,
        "test_metrics": test_metrics,
        "final_results": final_results,
        "targets": TARGETS,
        "elapsed_seconds": total_training_time_seconds,
        "total_training_time_seconds": total_training_time_seconds,
        "global_step": global_step,
        "seed": config.seed,
        "full_batch": True,
        "n_interior_per_step": config.n_interior,
        "n_boundary_per_step": config.n_boundary,
    }
    write_json(run_dir / "report.json", report)
    print("Final test results:")
    for name in (*TARGETS, *OPERATOR_METRICS):
        print(f"  {name:<34s} = {final_results[name]:.6e}")
    print(f"  {'total_training_time_seconds':<34s} = {total_training_time_seconds:.3f}")
    print(f"Finished. Report: {run_dir / 'report.json'}")


if __name__ == "__main__":
    main()
