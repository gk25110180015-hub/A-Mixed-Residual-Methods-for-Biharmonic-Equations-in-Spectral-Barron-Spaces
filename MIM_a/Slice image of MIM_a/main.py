
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

from data import *
from loss import *
from FFN import *
from utility import *


def make_slice_plots(model_u, dim, lambda_bc, device, result_dir, n_grid=50):

    x_vals = np.linspace(-1, 1, n_grid)
    X1, X2 = np.meshgrid(x_vals, x_vals)

    x1_flat = X1.ravel()
    x2_flat = X2.ravel()
    n_pts = len(x1_flat)

    X_grid = np.full((n_pts, dim), 0.5)
    X_grid[:, 0] = x1_flat
    X_grid[:, 1] = x2_flat

    X_tensor = torch.tensor(X_grid, dtype=torch.float64, device=device)

    model_u.eval()
    with torch.no_grad():
        u_pred_flat = model_u(X_tensor).cpu().numpy().ravel()
    u_pred = u_pred_flat.reshape(n_grid, n_grid)

    u_true_flat = true_solution(X_grid).ravel()
    u_true = u_true_flat.reshape(n_grid, n_grid)

    u_error = u_true - u_pred

    plots = [
        (u_pred, f"numerical_dim{dim}_lbc{lambda_bc}.png"),
        (u_true, f"true_dim{dim}_lbc{lambda_bc}.png"),
        (u_error, f"error_dim{dim}_lbc{lambda_bc}.png"),
    ]

    for Z, fname in plots:
        save_path = os.path.join(result_dir, fname)
        plot3Dsurf(X1, X2, Z, save_path=save_path, tilte="")


def run_experiment(DIM, LAMBDA_BC, device, result_dir):
   

    N_COLLOCATION = 8000
    N_BOUNDARY = 6000
    HIDDEN_LAYERS = 0
    HIDDEN_FEATURES = 200
    LEARNING_RATE = 1e-3
    EPOCHS_ADAM = 50000
    EPOCHS_LBFGS = 10000
    LOG_INTERVAL = 500
    activ = 'relu5'

    print(f"\n{'='*70}")
    print(f"  开始实验: DIM={DIM}, lambda_bc={LAMBDA_BC}")
    print(f"{'='*70}")

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=DIM,
        domain_bounds=(-1.0, 1.0),
        device=device
    )

    model_u = FFN(
        input_dim=DIM,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device)

    model_p = FFN(
        input_dim=DIM,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device)

    params = list(model_u.parameters()) + list(model_p.parameters())

    optimizer_adam = torch.optim.Adam(params, lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, 'min', factor=0.5, patience=1000
    )

    error_epochs = []
    error_u = []
    error_grad_u = []
    error_lap_u = []
    error_grad_lap_u = []
    error_biharmonic = []

    train_start_time = time.time()

    print(f"--- 开始 Adam 训练 ({EPOCHS_ADAM} Epochs) ---")
    for epoch in range(1, EPOCHS_ADAM + 1):
        model_u.train()
        model_p.train()
        optimizer_adam.zero_grad()

        losses = calculate_loss(model_u, model_p, data_generator, lambda_bc=LAMBDA_BC)
        total_loss = losses["total_loss"]
        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            u_rel_err        = calculate_relative_l2_error(model_u, DIM, device)
            grad_u_rel_err   = calculate_grad_u_relative_l2_error(model_u, DIM, device)
            lap_u_rel_err    = calculate_lap_u_relative_l2_error(model_p, DIM, device)
            grad_lap_u_rel_err = calculate_grad_lap_u_relative_l2_error(model_p, DIM, device)
            bihar_u_rel_err  = calculate_biharmonic_u_relative_l2_error(model_p, DIM, device)

            print(f"Adam Epoch {epoch:6d} | L_tot: {total_loss:7.1e} | "
                  f"Err u: {u_rel_err:6.1e} | ∇u: {grad_u_rel_err:6.1e} | "
                  f"Δu: {lap_u_rel_err:6.1e} | ∇Δu: {grad_lap_u_rel_err:6.1e} | "
                  f"Δ^2u: {bihar_u_rel_err:6.1e}")

            error_epochs.append(epoch)
            error_u.append(u_rel_err)
            error_grad_u.append(grad_u_rel_err)
            error_lap_u.append(lap_u_rel_err)
            error_grad_lap_u.append(grad_lap_u_rel_err)
            error_biharmonic.append(bihar_u_rel_err)

    print(f"\n--- 开始 L-BFGS 训练 ({EPOCHS_LBFGS} Epochs) ---")
    optimizer_lbfgs = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=15,
        tolerance_grad=1e-8,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        losses = calculate_loss(model_u, model_p, data_generator, lambda_bc=LAMBDA_BC)
        loss = losses["total_loss"]
        loss.backward()
        return loss

    u_rel_err = None
    for epoch in range(EPOCHS_ADAM + 1, EPOCHS_ADAM + EPOCHS_LBFGS + 1):
        model_u.train()
        model_p.train()
        optimizer_lbfgs.step(closure)

        if epoch % LOG_INTERVAL == 0:
            losses = calculate_loss(model_u, model_p, data_generator, lambda_bc=LAMBDA_BC)
            total_loss = losses["total_loss"]

            u_rel_err        = calculate_relative_l2_error(model_u, DIM, device)
            grad_u_rel_err   = calculate_grad_u_relative_l2_error(model_u, DIM, device)
            lap_u_rel_err    = calculate_lap_u_relative_l2_error(model_p, DIM, device)
            grad_lap_u_rel_err = calculate_grad_lap_u_relative_l2_error(model_p, DIM, device)
            bihar_u_rel_err  = calculate_biharmonic_u_relative_l2_error(model_p, DIM, device)

            print(f"LBFGS Epoch {epoch:6d} | L_tot: {total_loss:7.1e} | "
                  f"Err u: {u_rel_err:6.1e} | ∇u: {grad_u_rel_err:6.1e} | "
                  f"Δu: {lap_u_rel_err:6.1e} | ∇Δu: {grad_lap_u_rel_err:6.1e} | "
                  f"Δ^2u: {bihar_u_rel_err:6.1e}")

            error_epochs.append(epoch)
            error_u.append(u_rel_err)
            error_grad_u.append(grad_u_rel_err)
            error_lap_u.append(lap_u_rel_err)
            error_grad_lap_u.append(grad_lap_u_rel_err)
            error_biharmonic.append(bihar_u_rel_err)

        if u_rel_err is not None and u_rel_err <= 9e-14:
            print(f'training end early at epoch {epoch}')
            break

    total_time = time.time() - train_start_time

    print(f"\n--- Final Errors (DIM={DIM}, lambda_bc={LAMBDA_BC}) ---")
    final_u        = calculate_relative_l2_error(model_u, DIM, device)
    final_grad_u   = calculate_grad_u_relative_l2_error(model_u, DIM, device)
    final_lap_u    = calculate_lap_u_relative_l2_error(model_p, DIM, device)
    final_grad_lap = calculate_grad_lap_u_relative_l2_error(model_p, DIM, device)
    final_bihar    = calculate_biharmonic_u_relative_l2_error(model_p, DIM, device)

    losses_final = calculate_loss(model_u, model_p, data_generator, lambda_bc=LAMBDA_BC)
    final_total_loss = losses_final["total_loss"].item()

    print(f"Relative L2 Error for u:       {final_u:.2e}")
    print(f"Relative L2 Error for ∇u:      {final_grad_u:.2e}")
    print(f"Relative L2 Error for Δu:      {final_lap_u:.2e}")
    print(f"Relative L2 Error for ∇(Δu):  {final_grad_lap:.2e}")
    print(f"Relative L2 Error for Δ^2u:   {final_bihar:.2e}")

    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"总训练时间: {int(hours):02d}h {int(minutes):02d}m {seconds:05.2f}s  ({total_time:.1f} 秒)")

    csv_path = os.path.join(result_dir, f"error_history_{DIM}D_lbc{LAMBDA_BC}_{activ}_mim_a.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "err_u", "err_grad_u", "err_lap_u", "err_grad_lap_u", "err_biharmonic"])
        for row in zip(error_epochs, error_u, error_grad_u, error_lap_u, error_grad_lap_u, error_biharmonic):
            writer.writerow(row)
    print(f"\n误差历史已保存到: {csv_path}")

    print(f"\n正在生成切片图 (DIM={DIM}, lambda_bc={LAMBDA_BC}) ...")
    make_slice_plots(model_u, DIM, LAMBDA_BC, device, result_dir, n_grid=50)
    print("切片图已保存。")

    return {
        "dim": DIM,
        "lambda_bc": LAMBDA_BC,
        "final_total_loss": final_total_loss,
        "final_err_u": final_u,
        "final_err_grad_u": final_grad_u,
        "final_err_lap_u": final_lap_u,
        "final_err_grad_lap_u": final_grad_lap,
        "final_err_biharmonic": final_bihar,
        "total_time_s": total_time,
        "total_time_str": f"{int(hours):02d}h {int(minutes):02d}m {seconds:05.2f}s",
    }


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    result_dir = os.path.join(base_dir, "result")
    os.makedirs(result_dir, exist_ok=True)

    configs = [
        (3,100),(8,1000),(10, 9335)
    ]

    all_results = []
    for dim, lbc in configs:
        res = run_experiment(dim, lbc, device, result_dir)
        all_results.append(res)

    summary_path = os.path.join(result_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("MIM-a 双调和方程求解结果汇总\n")
        f.write("=" * 70 + "\n\n")
        for res in all_results:
            f.write(f"DIM={res['dim']}, lambda_bc={res['lambda_bc']}\n")
            f.write("-" * 50 + "\n")
            f.write(f"最后 Total Loss:              {res['final_total_loss']:.4e}\n")
            f.write(f"Final Relative L2 Error u:    {res['final_err_u']:.4e}\n")
            f.write(f"Final Relative L2 Error ∇u:   {res['final_err_grad_u']:.4e}\n")
            f.write(f"Final Relative L2 Error Δu:   {res['final_err_lap_u']:.4e}\n")
            f.write(f"Final Relative L2 Error ∇(Δu):{res['final_err_grad_lap_u']:.4e}\n")
            f.write(f"Final Relative L2 Error Δ^2u: {res['final_err_biharmonic']:.4e}\n")
            f.write(f"总训练时间:                    {res['total_time_str']}  ({res['total_time_s']:.1f} 秒)\n")
            f.write("\n")

    print(f"\n{'='*70}")
    print(f"所有实验完成！汇总结果已保存到: {summary_path}")
    print(f"{'='*70}")
