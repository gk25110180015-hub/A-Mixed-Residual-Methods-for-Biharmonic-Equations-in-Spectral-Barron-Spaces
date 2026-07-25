import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  
import sys
import time
import torch
import numpy as np
import pandas as pd

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from data import BiharmonicPINNDataGenerator
from loss import calculate_all_relative_l2_errors, calculate_loss, clear_test_data_cache
from FFN import FFN
from compiled_adam import CompiledMIMAdamLoss
from fused_lbfgs import FusedMIMLBFGSEvaluator


ACTIVATIONS = ["relu5"]


'''(2,  30,  15,  1,  1,  1, 1),
    (5, 50, 20, 1.5, 0.5, 2.5, 1),
    (6, 60, 25, 1.8, 0.4, 3, 1),
    (10, 100, 35, 2.3, 0.08, 6, 1)
'''
DIM_CONFIGS = [
    (2,  30,  15,  1,  1,  1, 1),
    (5, 50, 20, 1.5, 0.5, 2.5, 1),
    (6, 60, 25, 1.8, 0.4, 3, 1),
    (8, 80, 30, 2, 0.25, 4, 1)
]

N_COLLOCATION   = 8000
N_BOUNDARY      = 6000
HIDDEN_LAYERS   = 0
HIDDEN_FEATURES = 200
LEARNING_RATE   = 1e-3
EPOCHS_ADAM     = 40000
EPOCHS_LBFGS    = 18000
LOG_INTERVAL    = 500
ADAPTIVE_INTERVAL = 4000
ADAPTIVE_EPS = 1e-12
ADAPTIVE_WEIGHT_MIN = 1e-6
ADAPTIVE_WEIGHT_MAX = 1e6


LOSS_WEIGHT_KEYS = {
    "lambda_1": "loss_pde1_div_psi1",
    "lambda_2": "loss_comp1_psi1_grad_phi1",
    "lambda_3": "loss_pde2_phi1_div_psi0",
    "lambda_4": "loss_comp2_psi0_grad_phi0",
    "lambda_bc1": "loss_bc_u",
    "lambda_bc2": "loss_bc_dn",
}


def _grad_abs_stats(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    mean_values, max_values = [], []
    for grad in grads:
        if grad is None:
            continue
        abs_grad = grad.detach().abs()
        mean_values.append(abs_grad.mean())
        max_values.append(abs_grad.max())

    if not mean_values:
        zero = torch.zeros((), dtype=loss.dtype, device=loss.device)
        return zero, zero

    return torch.stack(mean_values).mean(), torch.stack(max_values).max()


def update_adaptive_weights(losses, params):
    grad_stats = {
        weight_name: _grad_abs_stats(losses[loss_name], params)
        for weight_name, loss_name in LOSS_WEIGHT_KEYS.items()
    }
    bc_grad_ref = torch.maximum(
        grad_stats["lambda_bc1"][1],
        grad_stats["lambda_bc2"][1]
    ).clamp_min(ADAPTIVE_EPS)

    adaptive_weights = {}
    for weight_name, (mean_grad, _) in grad_stats.items():
        weight = bc_grad_ref / mean_grad.clamp_min(ADAPTIVE_EPS)
        adaptive_weights[weight_name] = weight.clamp(
            ADAPTIVE_WEIGHT_MIN, ADAPTIVE_WEIGHT_MAX
        ).item()
    return adaptive_weights


def format_weights(weights):
    order = ["lambda_1", "lambda_2", "lambda_3", "lambda_4", "lambda_bc1", "lambda_bc2"]
    return ", ".join(f"{name}={weights[name]:.3e}" for name in order)


def run_single(activ, dim, lambda_bc1, lambda_bc2, lambda_1, lambda_2, lambda_3, lambda_4, device):
    
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=dim,
        domain_bounds=(-1.0, 1.0),
        device=device,
        dtype=torch.float32,
    )

    model_phi_0 = FFN(dim, 1,   HIDDEN_LAYERS, HIDDEN_FEATURES, activation=activ).to(device)
    model_psi_0 = FFN(dim, dim, HIDDEN_LAYERS, HIDDEN_FEATURES, activation=activ).to(device)
    model_phi_1 = FFN(dim, 1,   HIDDEN_LAYERS, HIDDEN_FEATURES, activation=activ).to(device)
    model_psi_1 = FFN(dim, dim, HIDDEN_LAYERS, HIDDEN_FEATURES, activation=activ).to(device)

    params = (list(model_phi_0.parameters()) + list(model_psi_0.parameters()) +
              list(model_phi_1.parameters()) + list(model_psi_1.parameters()))

    epoch_records, error_u, error_grad_u = [], [], []
    error_lap_u, error_grad_lap_u, error_biharmonic = [], [], []

    last_total_loss = float("nan")
    adaptive_weights = {
        "lambda_bc1": lambda_bc1,
        "lambda_bc2": lambda_bc2,
        "lambda_1": lambda_1,
        "lambda_2": lambda_2,
        "lambda_3": lambda_3,
        "lambda_4": lambda_4,
    }

    start_time = time.time()

   
    optimizer_adam = torch.optim.Adam(
        params, lr=LEARNING_RATE, fused=(device.type == "cuda")
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, "min", factor=0.5, patience=1000)
    adam_loss_evaluator = CompiledMIMAdamLoss(data_generator)
    print(f"Adam 损失后端: {adam_loss_evaluator.backend}")

    print(f"\n===== 阶段一: Adam (epochs 1 ~ {EPOCHS_ADAM}) =====")
    for epoch in range(1, EPOCHS_ADAM + 1):
        model_phi_0.train(); model_psi_0.train()
        model_phi_1.train(); model_psi_1.train()

        optimizer_adam.zero_grad(set_to_none=True)
        if epoch % ADAPTIVE_INTERVAL == 0:
            
            statistic_losses = calculate_loss(
                model_phi_0, model_psi_0, model_phi_1, model_psi_1,
                data_generator, **adaptive_weights
            )
            adaptive_weights = update_adaptive_weights(statistic_losses, params)
            print(f"[Adaptive] Epoch {epoch:6d} | {format_weights(adaptive_weights)}")
            optimizer_adam.zero_grad(set_to_none=True)

        losses = adam_loss_evaluator(
            model_phi_0, model_psi_0, model_phi_1, model_psi_1,
            **adaptive_weights
        )

        total_loss = losses["total_loss"]
        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            u_e, gu_e, lu_e, glu_e, bihar_e = calculate_all_relative_l2_errors(
                model_phi_0, model_psi_0, model_phi_1, model_psi_1, dim, device
            )

            last_total_loss = total_loss.item()
            print(f"Epoch {epoch:6d} | L_tot: {last_total_loss:7.1e} | "
                  f"u: {u_e:6.1e} | ∇u: {gu_e:6.1e} | "
                  f"Δu: {lu_e:6.1e} | ∇Δu: {glu_e:6.1e} | Δ^2u: {bihar_e:6.1e}")

            epoch_records.append(epoch)
            error_u.append(u_e); error_grad_u.append(gu_e)
            error_lap_u.append(lu_e); error_grad_lap_u.append(glu_e)
            error_biharmonic.append(bihar_e)


    del optimizer_adam, scheduler, adam_loss_evaluator
    clear_test_data_cache()
    model_phi_0.double(); model_psi_0.double()
    model_phi_1.double(); model_psi_1.double()
    data_generator.to(dtype=torch.float64)
    params = (list(model_phi_0.parameters()) + list(model_psi_0.parameters()) +
              list(model_phi_1.parameters()) + list(model_psi_1.parameters()))

    
    optimizer_lbfgs = torch.optim.LBFGS(
        params, lr=1.0, max_iter=12,max_eval=15,
        tolerance_grad=1e-10, tolerance_change=1e-11,
        history_size=25, line_search_fn="strong_wolfe"
    )
    lbfgs_evaluator = FusedMIMLBFGSEvaluator(
        data_generator, **adaptive_weights
    )
    print(f"L-BFGS 梯度后端: {lbfgs_evaluator.backend}")

    print(f"\n===== 阶段二: L-BFGS (epochs {EPOCHS_ADAM + 1} ~ {EPOCHS_ADAM + EPOCHS_LBFGS}) =====")
    for epoch in range(EPOCHS_ADAM + 1, EPOCHS_ADAM + EPOCHS_LBFGS + 1):
        model_phi_0.train(); model_psi_0.train()
        model_phi_1.train(); model_psi_1.train()

        def closure():
            optimizer_lbfgs.zero_grad(set_to_none=True)
            return lbfgs_evaluator.value_and_set_grad(
                model_phi_0, model_psi_0, model_phi_1, model_psi_1
            )

        total_loss = optimizer_lbfgs.step(closure)

        if epoch % LOG_INTERVAL == 0:
            u_e, gu_e, lu_e, glu_e, bihar_e = calculate_all_relative_l2_errors(
                model_phi_0, model_psi_0, model_phi_1, model_psi_1, dim, device
            )

            last_total_loss = total_loss.item() if total_loss is not None else last_total_loss
            print(f"Epoch {epoch:6d} | L_tot: {last_total_loss:7.1e} | "
                  f"u: {u_e:6.1e} | ∇u: {gu_e:6.1e} | "
                  f"Δu: {lu_e:6.1e} | ∇Δu: {glu_e:6.1e} | Δ^2u: {bihar_e:6.1e}")

            epoch_records.append(epoch)
            error_u.append(u_e); error_grad_u.append(gu_e)
            error_lap_u.append(lu_e); error_grad_lap_u.append(glu_e)
            error_biharmonic.append(bihar_e)

    total_time = time.time() - start_time

    
    print("\n--- Final Relative L2 Errors ---")
    final_u, final_gu, final_lu, final_glu, final_bihar = calculate_all_relative_l2_errors(
        model_phi_0, model_psi_0, model_phi_1, model_psi_1, dim, device
    )

    print(f"u:       {final_u:.6e}")
    print(f"∇u:      {final_gu:.6e}")
    print(f"Δu:      {final_lu:.6e}")
    print(f"∇(Δu):   {final_glu:.6e}")
    print(f"Δ^2u:    {final_bihar:.6e}")
    print(f"\n总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")

    final_errors = {
        "final_u":     final_u,
        "final_gu":    final_gu,
        "final_lu":    final_lu,
        "final_glu":   final_glu,
        "final_bihar": final_bihar,
    }

    df_errors = pd.DataFrame({
        "epoch":            epoch_records,
        "error_u":          error_u,
        "error_grad_u":     error_grad_u,
        "error_lap_u":      error_lap_u,
        "error_grad_lap_u": error_grad_lap_u,
        "error_biharmonic": error_biharmonic,
        "training_time_s":  round(total_time, 2),
        "training_time_min": round(total_time / 60, 2),
    })

    return last_total_loss, final_errors, total_time, df_errors, adaptive_weights



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    result_dir = os.path.join(SCRIPT_DIR, "result")
    os.makedirs(result_dir, exist_ok=True)

    summary_rows = []

    for activ in ACTIVATIONS:
        for (dim, lam_bc1, lam_bc2, lam_1, lam_2, lam_3, lam_4) in DIM_CONFIGS:
            tag = f"dim{dim}_{activ}"
            print(f"\n{'='*70}")
            print(f"  配置: activ={activ}, dim={dim}, "
                  f"lambda_bc1={lam_bc1}, lambda_bc2={lam_bc2}, "
                  f"lambda_1={lam_1}, lambda_2={lam_2}, "
                  f"lambda_3={lam_3}, lambda_4={lam_4}")
            print(f"{'='*70}")

            last_loss, final_errors, total_time, df_errors, final_weights = run_single(
                activ=activ, dim=dim,
                lambda_bc1=lam_bc1, lambda_bc2=lam_bc2,
                lambda_1=lam_1, lambda_2=lam_2,
                lambda_3=lam_3, lambda_4=lam_4,
                device=device
            )

           
            csv_path = os.path.join(result_dir, f"mim_b_errors_{dim}D_{activ}.csv")
            df_errors.to_csv(csv_path, index=False)
            print(f"误差数据已保存到 {csv_path}")

            
            summary_rows.append({
                "activation":   activ,
                "dim":          dim,
                "lambda_bc1":   final_weights["lambda_bc1"],
                "lambda_bc2":   final_weights["lambda_bc2"],
                "lambda_1":     final_weights["lambda_1"],
                "lambda_2":     final_weights["lambda_2"],
                "lambda_3":     final_weights["lambda_3"],
                "lambda_4":     final_weights["lambda_4"],
                "last_loss":    last_loss,
                "final_u":      final_errors["final_u"],
                "final_grad_u": final_errors["final_gu"],
                "final_lap_u":  final_errors["final_lu"],
                "final_grad_lap_u": final_errors["final_glu"],
                "final_biharmonic": final_errors["final_bihar"],
                "total_time_s": round(total_time, 2),
                "total_time_min": round(total_time / 60, 2),
            })

  
    df_summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(result_dir, "mim_b_tune_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"\n{'='*70}")
    print(f"全部 {len(summary_rows)} 组实验完成，汇总结果已保存到 {summary_path}")
    print(df_summary.to_string(index=False))
