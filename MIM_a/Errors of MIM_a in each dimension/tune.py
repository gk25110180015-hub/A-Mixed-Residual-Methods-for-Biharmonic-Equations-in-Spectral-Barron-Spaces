
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import sys
import time
import csv

import torch
import numpy as np

torch.set_default_dtype(torch.float64)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import BiharmonicPINNDataGenerator
from FFN import FFN
from loss import (
    calculate_loss,
    calculate_all_relative_l2_errors,
    get_error_test_data,
)


N_COLLOCATION  = 8000
N_BOUNDARY     = 6000
HIDDEN_LAYERS  = 0
HIDDEN_FEATURES = 200
LEARNING_RATE  = 1e-3
EPOCHS_ADAM    = 50000
EPOCHS_LBFGS   = 10000
LOG_INTERVAL   = 500
ADAPT_WEIGHT_INTERVAL = 10000
ADAPT_WEIGHT_ALPHA = 0.05
GRAD_NORM_EPS = 1e-8
MIN_LAMBDA_BC_U = 50.0
MIN_LAMBDA_BC_DN = 100.0


def get_last_layer_params(model_u, model_p):
    """Use both networks' output layers as theta_last for gradient balancing."""
    return list(model_u.network[-1].parameters()) + list(model_p.network[-1].parameters())


def grad_l2_norm(loss, params):
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    norm_sq = loss.new_tensor(0.0)
    for grad in grads:
        if grad is not None:
            norm_sq = norm_sq + torch.sum(grad.detach() ** 2)
    return torch.sqrt(norm_sq)


def compose_total_loss(losses, weights):
    return (
        weights["pde1"] * losses["loss_pde1_lap_p"]
        + losses["loss_pde2_p_lap_u"]
        + weights["bc_u"] * losses["loss_bc_u"]
        + weights["bc_dn"] * losses["loss_bc_dn"]
    )


def update_adaptive_weights(losses, last_layer_params, weights):
    grad_norms = {
        "pde1": grad_l2_norm(losses["loss_pde1_lap_p"], last_layer_params),
        "pde2": grad_l2_norm(losses["loss_pde2_p_lap_u"], last_layer_params),
        "bc_u": grad_l2_norm(losses["loss_bc_u"], last_layer_params),
        "bc_dn": grad_l2_norm(losses["loss_bc_dn"], last_layer_params),
    }
    ref_norm = grad_norms["pde2"]

    targets = {
        "pde1": ref_norm / (grad_norms["pde1"] + GRAD_NORM_EPS),
        "bc_u": ref_norm / (grad_norms["bc_u"] + GRAD_NORM_EPS),
        "bc_dn": ref_norm / (grad_norms["bc_dn"] + GRAD_NORM_EPS),
    }

    for name, target in targets.items():
        if torch.isfinite(target):
            weights[name] = (1.0 - ADAPT_WEIGHT_ALPHA) * weights[name] + ADAPT_WEIGHT_ALPHA * target.item()

    weights["bc_u"] = max(weights["bc_u"], MIN_LAMBDA_BC_U)
    weights["bc_dn"] = max(weights["bc_dn"], MIN_LAMBDA_BC_DN)
    return grad_norms


def run_one(dim, lambda_bc_u, lambda_bc_dn, lambda_pde1, activ, device, result_dir):
 
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    np.random.seed(42)

    print(f"\n{'='*72}")
    print(
        f"  实验开始: activ={activ}  dim={dim}  "
        f"lambda_bc_u={lambda_bc_u}  lambda_bc_dn={lambda_bc_dn}  lambda_pde1={lambda_pde1}"
    )
    print(f"{'='*72}")

    # ── 数据 ──────────────────────────────────────────────────────────────────
    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=dim,
        domain_bounds=(-1.0, 1.0),
        device=device,
    )
    error_test_data = get_error_test_data(dim, device)

    
    model_u = FFN(
        input_dim=dim, output_dim=1,
        hidden_layers=HIDDEN_LAYERS, hidden_features=HIDDEN_FEATURES,
        activation=activ,
    ).to(device)

    model_p = FFN(
        input_dim=dim, output_dim=1,
        hidden_layers=HIDDEN_LAYERS, hidden_features=HIDDEN_FEATURES,
        activation=activ,
    ).to(device)

    params = list(model_u.parameters()) + list(model_p.parameters())
    last_layer_params = get_last_layer_params(model_u, model_p)

    loss_weights = {
        "pde1": float(lambda_pde1),
        "bc_u": max(float(lambda_bc_u), MIN_LAMBDA_BC_U),
        "bc_dn": max(float(lambda_bc_dn), MIN_LAMBDA_BC_DN),
    }
    last_grad_norms = None

    
    error_epochs     = []
    error_u          = []
    error_grad_u     = []
    error_lap_u      = []
    error_grad_lap_u = []
    error_biharmonic = []
    train_loss_pde1  = []
    train_loss_pde2  = []
    train_loss_bc_u  = []
    train_loss_bc_dn = []
    weight_pde1      = []
    weight_bc_u      = []
    weight_bc_dn     = []

    last_total_loss = None
    last_log_line   = ""        
    u_rel_err       = float("inf")

    train_start = time.time()

   
    optimizer_adam = torch.optim.Adam(params, lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, "min", factor=0.5, patience=1000
    )

    print(f"--- 开始 Adam 训练 ({EPOCHS_ADAM} Epochs) ---")
    for epoch in range(1, EPOCHS_ADAM + 1):
        model_u.train()
        model_p.train()
        optimizer_adam.zero_grad()

        losses = calculate_loss(
            model_u, model_p, data_generator,
            lambda_bc_u=loss_weights["bc_u"],
            lambda_bc_dn=loss_weights["bc_dn"],
            lambda_pde1=loss_weights["pde1"],
        )
        if epoch % ADAPT_WEIGHT_INTERVAL == 0:
            last_grad_norms = update_adaptive_weights(losses, last_layer_params, loss_weights)

        total_loss = compose_total_loss(losses, loss_weights)
        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            rel_errors = calculate_all_relative_l2_errors(
                model_u, model_p, dim, device, test_data=error_test_data
            )
            u_rel_err          = rel_errors["u"]
            grad_u_rel_err     = rel_errors["grad_u"]
            lap_u_rel_err      = rel_errors["lap_u"]
            grad_lap_u_rel_err = rel_errors["grad_lap_u"]
            bihar_u_rel_err    = rel_errors["biharmonic"]

            last_total_loss = total_loss.item()
            loss_pde1_item = losses["loss_pde1_lap_p"].item()
            loss_pde2_item = losses["loss_pde2_p_lap_u"].item()
            loss_bc_u_item = losses["loss_bc_u"].item()
            loss_bc_dn_item = losses["loss_bc_dn"].item()
            line = (
                f"Adam Epoch {epoch:6d} | L_tot: {total_loss:7.1e} | "
                f"L_pde1: {loss_pde1_item:6.1e} | L_pde2: {loss_pde2_item:6.1e} | "
                f"L_bcu: {loss_bc_u_item:6.1e} | L_bcdn: {loss_bc_dn_item:6.1e} | "
                f"Err u: {u_rel_err:6.1e} | ∇u: {grad_u_rel_err:6.1e} | "
                f"Δu: {lap_u_rel_err:6.1e} | ∇Δu: {grad_lap_u_rel_err:6.1e} | "
                f"Δ^2u: {bihar_u_rel_err:6.1e} | "
                f"w: pde1={loss_weights['pde1']:.2e}, "
                f"bc_u={loss_weights['bc_u']:.2e}, bc_dn={loss_weights['bc_dn']:.2e}"
            )
            last_log_line = line
            print(line)

            error_epochs.append(epoch)
            error_u.append(u_rel_err)
            error_grad_u.append(grad_u_rel_err)
            error_lap_u.append(lap_u_rel_err)
            error_grad_lap_u.append(grad_lap_u_rel_err)
            error_biharmonic.append(bihar_u_rel_err)
            train_loss_pde1.append(loss_pde1_item)
            train_loss_pde2.append(loss_pde2_item)
            train_loss_bc_u.append(loss_bc_u_item)
            train_loss_bc_dn.append(loss_bc_dn_item)
            weight_pde1.append(loss_weights["pde1"])
            weight_bc_u.append(loss_weights["bc_u"])
            weight_bc_dn.append(loss_weights["bc_dn"])

    print(
        "\nAdam 自适应权重冻结用于 L-BFGS: "
        f"lambda_pde1={loss_weights['pde1']:.6e}, "
        f"lambda_bc_u={loss_weights['bc_u']:.6e}, "
        f"lambda_bc_dn={loss_weights['bc_dn']:.6e}"
    )
    if last_grad_norms is not None:
        print(
            "最后一次 Adam 梯度范数: "
            f"G_pde1={last_grad_norms['pde1'].item():.6e}, "
            f"G_pde2={last_grad_norms['pde2'].item():.6e}, "
            f"G_bc_u={last_grad_norms['bc_u'].item():.6e}, "
            f"G_bc_dn={last_grad_norms['bc_dn'].item():.6e}"
        )

    
    optimizer_lbfgs = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=15,
        tolerance_grad=1e-8,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        lss = calculate_loss(
            model_u, model_p, data_generator,
            lambda_bc_u=loss_weights["bc_u"],
            lambda_bc_dn=loss_weights["bc_dn"],
            lambda_pde1=loss_weights["pde1"],
        )
        lss["total_loss"].backward()
        return lss["total_loss"]

    print(f"\n--- 开始 L-BFGS 训练 ({EPOCHS_LBFGS} Epochs) ---")
    for epoch in range(EPOCHS_ADAM + 1, EPOCHS_ADAM + EPOCHS_LBFGS + 1):
        model_u.train()
        model_p.train()
        optimizer_lbfgs.step(closure)

        if epoch % LOG_INTERVAL == 0:
            losses_eval = calculate_loss(
                model_u, model_p, data_generator,
                lambda_bc_u=loss_weights["bc_u"],
                lambda_bc_dn=loss_weights["bc_dn"],
                lambda_pde1=loss_weights["pde1"],
            )
            total_loss  = losses_eval["total_loss"]

            rel_errors = calculate_all_relative_l2_errors(
                model_u, model_p, dim, device, test_data=error_test_data
            )
            u_rel_err          = rel_errors["u"]
            grad_u_rel_err     = rel_errors["grad_u"]
            lap_u_rel_err      = rel_errors["lap_u"]
            grad_lap_u_rel_err = rel_errors["grad_lap_u"]
            bihar_u_rel_err    = rel_errors["biharmonic"]

            last_total_loss = total_loss.item()
            loss_pde1_item = losses_eval["loss_pde1_lap_p"].item()
            loss_pde2_item = losses_eval["loss_pde2_p_lap_u"].item()
            loss_bc_u_item = losses_eval["loss_bc_u"].item()
            loss_bc_dn_item = losses_eval["loss_bc_dn"].item()
            line = (
                f"LBFGS Epoch {epoch:6d} | L_tot: {total_loss:7.1e} | "
                f"L_pde1: {loss_pde1_item:6.1e} | L_pde2: {loss_pde2_item:6.1e} | "
                f"L_bcu: {loss_bc_u_item:6.1e} | L_bcdn: {loss_bc_dn_item:6.1e} | "
                f"Err u: {u_rel_err:6.1e} | ∇u: {grad_u_rel_err:6.1e} | "
                f"Δu: {lap_u_rel_err:6.1e} | ∇Δu: {grad_lap_u_rel_err:6.1e} | "
                f"Δ^2u: {bihar_u_rel_err:6.1e}"
            )
            last_log_line = line
            print(line)

            error_epochs.append(epoch)
            error_u.append(u_rel_err)
            error_grad_u.append(grad_u_rel_err)
            error_lap_u.append(lap_u_rel_err)
            error_grad_lap_u.append(grad_lap_u_rel_err)
            error_biharmonic.append(bihar_u_rel_err)
            train_loss_pde1.append(loss_pde1_item)
            train_loss_pde2.append(loss_pde2_item)
            train_loss_bc_u.append(loss_bc_u_item)
            train_loss_bc_dn.append(loss_bc_dn_item)
            weight_pde1.append(loss_weights["pde1"])
            weight_bc_u.append(loss_weights["bc_u"])
            weight_bc_dn.append(loss_weights["bc_dn"])

        if u_rel_err <= 0.00000000000009:
            print(f"training end at epoch {epoch}")
            break

    total_time = time.time() - train_start

    
    print("\n--- Final Relative L2 Errors ---")
    final_errors = calculate_all_relative_l2_errors(
        model_u, model_p, dim, device, test_data=error_test_data
    )
    final_u          = final_errors["u"]
    final_grad_u     = final_errors["grad_u"]
    final_lap_u      = final_errors["lap_u"]
    final_grad_lap_u = final_errors["grad_lap_u"]
    final_bihar      = final_errors["biharmonic"]

    print(f"Relative L2 Error for u:       {final_u:.6e}")
    print(f"Relative L2 Error for ∇u:      {final_grad_u:.6e}")
    print(f"Relative L2 Error for Δu:      {final_lap_u:.6e}")
    print(f"Relative L2 Error for ∇(Δu):   {final_grad_lap_u:.6e}")
    print(f"Relative L2 Error for Δ^2u:    {final_bihar:.6e}")

    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"总训练时间: {int(hours):02d}h {int(minutes):02d}m {seconds:05.2f}s  ({total_time:.1f} 秒)")
    print(f"\n最后一次打印的 Loss 行:\n  {last_log_line}")

    
    os.makedirs(result_dir, exist_ok=True)
    csv_name = (
        f"mim_a_errors_{dim}D_{activ}"
        f"_lbcu{lambda_bc_u}_lbcdn{lambda_bc_dn}_lpde1{lambda_pde1}.csv"
    )
    csv_path = os.path.join(result_dir, csv_name)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "err_u", "err_grad_u",
            "err_lap_u", "err_grad_lap_u", "err_biharmonic",
            "train_loss_pde1", "train_loss_pde2", "train_loss_bc_u", "train_loss_bc_dn",
            "lambda_pde1", "lambda_bc_u", "lambda_bc_dn",
        ])
        for row in zip(
            error_epochs, error_u, error_grad_u,
            error_lap_u, error_grad_lap_u, error_biharmonic,
            train_loss_pde1, train_loss_pde2, train_loss_bc_u, train_loss_bc_dn,
            weight_pde1, weight_bc_u, weight_bc_dn,
        ):
            writer.writerow(row)
    print(f"误差历史已保存到: {csv_path}")

    return {
        "activ":               activ,
        "dim":                 dim,
        "lambda_bc_u":         lambda_bc_u,
        "lambda_bc_dn":        lambda_bc_dn,
        "lambda_pde1":         lambda_pde1,
        "adam_final_lambda_bc_u": loss_weights["bc_u"],
        "adam_final_lambda_bc_dn": loss_weights["bc_dn"],
        "adam_final_lambda_pde1": loss_weights["pde1"],
        "last_log_line":       last_log_line,
        "last_total_loss":     last_total_loss,
        "final_err_u":         final_u,
        "final_err_grad_u":    final_grad_u,
        "final_err_lap_u":     final_lap_u,
        "final_err_grad_lap_u": final_grad_lap_u,
        "final_err_biharmonic": final_bihar,
        "total_time_s":        total_time,
    }



if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device} (Physical GPU 1)")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    result_dir = os.path.join(script_dir, "result")

    activations     = ["relu3","relu5"]
    dim_lambda_pairs = [(8,200,500,20),(10, 400, 1000, 40)]

    all_results = []
    for activ in activations:
        for dim, lambda_bc_u, lambda_bc_dn, lambda_pde1 in dim_lambda_pairs:
            result = run_one(dim, lambda_bc_u, lambda_bc_dn, lambda_pde1, activ, device, result_dir)
            all_results.append(result)

    summary_path = os.path.join(result_dir, "mim_a_tune_summary.csv")
    fieldnames = [
        "activ", "dim", "lambda_bc_u", "lambda_bc_dn", "lambda_pde1",
        "adam_final_lambda_bc_u", "adam_final_lambda_bc_dn", "adam_final_lambda_pde1",
        "last_total_loss",
        "final_err_u", "final_err_grad_u",
        "final_err_lap_u", "final_err_grad_lap_u", "final_err_biharmonic",
        "total_time_s",
        "last_log_line",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n汇总结果已保存到: {summary_path}")

    print("\n" + "="*80)
    print("  所有实验完成 — 汇总")
    print("="*80)
    header = f"{'activ':6s} {'dim':>3s} {'lbc_u':>7s} {'lbc_dn':>7s} {'lpde1':>7s} | {'L_tot':>9s} | {'u':>9s} | {'∇u':>9s} | {'Δu':>9s} | {'∇Δu':>9s} | {'Δ^2u':>9s} | {'time':>12s}"
    print(header)
    print("-" * len(header))
    for r in all_results:
        hours, rem = divmod(r["total_time_s"], 3600)
        minutes, seconds = divmod(rem, 60)
        t_str = f"{int(hours):02d}h{int(minutes):02d}m{seconds:04.1f}s"
        print(
            f"{r['activ']:6s} {r['dim']:>3d} {r['lambda_bc_u']:>7} {r['lambda_bc_dn']:>7} {r['lambda_pde1']:>7} | "
            f"{r['last_total_loss']:9.2e} | "
            f"{r['final_err_u']:9.2e} | "
            f"{r['final_err_grad_u']:9.2e} | "
            f"{r['final_err_lap_u']:9.2e} | "
            f"{r['final_err_grad_lap_u']:9.2e} | "
            f"{r['final_err_biharmonic']:9.2e} | "
            f"{t_str:>12s}"
        )
