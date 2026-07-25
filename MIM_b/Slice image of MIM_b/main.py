
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time
import pandas as pd

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

from data import *
from loss import *
from FFN import *
from utility import *

def generate_slice_plots(model, dim, device, result_dir, lambda_bc,lambda_1,lambda_2,lambda_3, activ):
    
    N_GRID = 50
    x1_arr = np.linspace(-1.0, 1.0, N_GRID)
    x2_arr = np.linspace(-1.0, 1.0, N_GRID)
    X1, X2 = np.meshgrid(x1_arr, x2_arr)

    x1_flat = X1.ravel()
    x2_flat = X2.ravel()
    n_pts = len(x1_flat)

    X_input = np.zeros((n_pts, dim))
    X_input[:, 0] = x1_flat
    X_input[:, 1] = x2_flat
    X_input[:, 2:] = 0.5  

    X_tensor = torch.tensor(X_input, dtype=torch.float64, device=device)

    model.eval()
    with torch.no_grad():
        u_pred = model(X_tensor).cpu().numpy().reshape(N_GRID, N_GRID)

    u_true_vals = true_solution(X_input).reshape(N_GRID, N_GRID)
    u_error = u_true_vals - u_pred

    tag = f"{dim}D_lbc{lambda_bc}_l1{lambda_1}_l2{lambda_2}_l3{lambda_3}_{activ}"

    plot3Dsurf(X1, X2, u_pred,
               save_path=os.path.join(result_dir, f"mim_b_numerical_{tag}.png"),
               tilte="")

    plot3Dsurf(X1, X2, u_true_vals,
               save_path=os.path.join(result_dir, f"mim_b_true_{tag}.png"),
               tilte="")

    plot3Dsurf(X1, X2, u_error,
               save_path=os.path.join(result_dir, f"mim_b_error_{tag}.png"),
               tilte="")

    print(f"切片图已保存到 {result_dir}")



def run_experiment(dim, lambda_bc, lambda_1, lambda_2, lambda_3, result_dir, device, activ='relu3'):
    
    N_COLLOCATION = 8000
    N_BOUNDARY = 6000
    HIDDEN_LAYERS = 0
    HIDDEN_FEATURES = 200
    LEARNING_RATE = 1e-3
    EPOCHS_ADAM = 50000
    EPOCHS_LBFGS = 10000
    LOG_INTERVAL = 500

    config_name = f"dim{dim}_lbc{lambda_bc}_l1{lambda_1}_l2{lambda_2}_l3{lambda_3}"

    print(f"\n{'='*70}")
    print(f"实验配置: dim={dim}, lambda_bc={lambda_bc}, "
          f"lambda_1={lambda_1}, lambda_2={lambda_2}, lambda_3={lambda_3}")
    print(f"{'='*70}")

    
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=dim,
        domain_bounds=(-1.0, 1.0),
        device=device
    )

    
    model_phi_0 = FFN(
        input_dim=dim, output_dim=1,
        hidden_layers=HIDDEN_LAYERS, hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device).double()

    model_psi_0 = FFN(
        input_dim=dim, output_dim=dim,
        hidden_layers=HIDDEN_LAYERS, hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device).double()

    model_phi_1 = FFN(
        input_dim=dim, output_dim=1,
        hidden_layers=HIDDEN_LAYERS, hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device).double()

    model_psi_1 = FFN(
        input_dim=dim, output_dim=dim,
        hidden_layers=HIDDEN_LAYERS, hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device).double()

    params = (list(model_phi_0.parameters()) + list(model_psi_0.parameters()) +
              list(model_phi_1.parameters()) + list(model_psi_1.parameters()))

   
    epoch_records = []
    error_u = []
    error_grad_u = []
    error_lap_u = []
    error_grad_lap_u = []
    error_biharmonic = []

    last_total_loss = None
    start_time = time.time()

    
    optimizer_adam = torch.optim.Adam(params, lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, 'min', factor=0.5, patience=1000)

    print(f"\n===== 阶段一: Adam 优化器 (epochs 1 ~ {EPOCHS_ADAM}) =====")
    for epoch in range(1, EPOCHS_ADAM + 1):

        model_phi_0.train()
        model_psi_0.train()
        model_phi_1.train()
        model_psi_1.train()

        optimizer_adam.zero_grad()
        losses = calculate_loss(
            model_phi_0, model_psi_0, model_phi_1, model_psi_1,
            data_generator,
            lambda_bc=lambda_bc, lambda_1=lambda_1,
            lambda_2=lambda_2, lambda_3=lambda_3
        )
        total_loss = losses["total_loss"]
        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            last_total_loss = total_loss.item()
            u_rel_err = calculate_relative_l2_error(model_phi_0, dim, device)
            grad_u_rel_err = calculate_grad_u_relative_l2_error(model_psi_0, dim, device)
            lap_u_rel_err = calculate_lap_u_relative_l2_error(model_phi_1, dim, device)
            grad_lap_u_rel_err = calculate_grad_lap_u_relative_l2_error(model_psi_1, dim, device)
            bihar_u_rel_err = calculate_biharmonic_u_relative_l2_error(model_psi_1, dim, device)

            print(f"Epoch {epoch:6d} | L_tot: {last_total_loss:7.1e} | "
                  f"u: {u_rel_err:6.1e} | "
                  f"∇u: {grad_u_rel_err:6.1e} | "
                  f"Δu: {lap_u_rel_err:6.1e} | "
                  f"∇Δu: {grad_lap_u_rel_err:6.1e} | "
                  f"Δ^2u: {bihar_u_rel_err:6.1e}")

            epoch_records.append(epoch)
            error_u.append(u_rel_err)
            error_grad_u.append(grad_u_rel_err)
            error_lap_u.append(lap_u_rel_err)
            error_grad_lap_u.append(grad_lap_u_rel_err)
            error_biharmonic.append(bihar_u_rel_err)

    
    optimizer_lbfgs = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=10,
        tolerance_grad=1e-8,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe"
    )

    print(f"\n===== 阶段二: L-BFGS 优化器 "
          f"(epochs {EPOCHS_ADAM + 1} ~ {EPOCHS_ADAM + EPOCHS_LBFGS}) =====")
    for epoch in range(EPOCHS_ADAM + 1, EPOCHS_ADAM + EPOCHS_LBFGS + 1):

        model_phi_0.train()
        model_psi_0.train()
        model_phi_1.train()
        model_psi_1.train()

        def closure():
            optimizer_lbfgs.zero_grad()
            ls = calculate_loss(
                model_phi_0, model_psi_0, model_phi_1, model_psi_1,
                data_generator,
                lambda_bc=lambda_bc, lambda_1=lambda_1,
                lambda_2=lambda_2, lambda_3=lambda_3
            )
            loss = ls["total_loss"]
            loss.backward()
            return loss

        step_loss = optimizer_lbfgs.step(closure)

        if epoch % LOG_INTERVAL == 0:
            if step_loss is not None:
                last_total_loss = step_loss.item()
            u_rel_err = calculate_relative_l2_error(model_phi_0, dim, device)
            grad_u_rel_err = calculate_grad_u_relative_l2_error(model_psi_0, dim, device)
            lap_u_rel_err = calculate_lap_u_relative_l2_error(model_phi_1, dim, device)
            grad_lap_u_rel_err = calculate_grad_lap_u_relative_l2_error(model_psi_1, dim, device)
            bihar_u_rel_err = calculate_biharmonic_u_relative_l2_error(model_psi_1, dim, device)

            print(f"Epoch {epoch:6d} | L_tot: {last_total_loss:7.1e} | "
                  f"u: {u_rel_err:6.1e} | "
                  f"∇u: {grad_u_rel_err:6.1e} | "
                  f"Δu: {lap_u_rel_err:6.1e} | "
                  f"∇Δu: {grad_lap_u_rel_err:6.1e} | "
                  f"Δ^2u: {bihar_u_rel_err:6.1e}")

            epoch_records.append(epoch)
            error_u.append(u_rel_err)
            error_grad_u.append(grad_u_rel_err)
            error_lap_u.append(lap_u_rel_err)
            error_grad_lap_u.append(grad_lap_u_rel_err)
            error_biharmonic.append(bihar_u_rel_err)

    end_time = time.time()
    total_time = end_time - start_time

    
    print("\n--- Final Relative L2 Errors ---")
    final_u_err = calculate_relative_l2_error(model_phi_0, dim, device)
    final_grad_u_err = calculate_grad_u_relative_l2_error(model_psi_0, dim, device)
    final_lap_u_err = calculate_lap_u_relative_l2_error(model_phi_1, dim, device)
    final_grad_lap_u_err = calculate_grad_lap_u_relative_l2_error(model_psi_1, dim, device)
    final_bihar_u_err = calculate_biharmonic_u_relative_l2_error(model_psi_1, dim, device)

    print(f"u:       {final_u_err:.6e}")
    print(f"∇u:      {final_grad_u_err:.6e}")
    print(f"Δu:      {final_lap_u_err:.6e}")
    print(f"∇(Δu):   {final_grad_lap_u_err:.6e}")
    print(f"Δ^2u:    {final_bihar_u_err:.6e}")
    print(f"\n总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")

    
    df = pd.DataFrame({
        'epoch': epoch_records,
        'error_u': error_u,
        'error_grad_u': error_grad_u,
        'error_lap_u': error_lap_u,
        'error_grad_lap_u': error_grad_lap_u,
        'error_biharmonic': error_biharmonic
    })
    csv_path = os.path.join(result_dir, f'mim_b_errors_{config_name}_{activ}.csv')
    df.to_csv(csv_path, index=False)
    print(f"误差数据已保存到 {csv_path}")

    generate_slice_plots(model_phi_0, dim, device, result_dir, lambda_bc,lambda_1,lambda_2,lambda_3, activ)

    return {
        'config_name': config_name,
        'dim': dim,
        'lambda_bc': lambda_bc,
        'lambda_1': lambda_1,
        'lambda_2': lambda_2,
        'lambda_3': lambda_3,
        'last_total_loss': last_total_loss,
        'final_u_err': final_u_err,
        'final_grad_u_err': final_grad_u_err,
        'final_lap_u_err': final_lap_u_err,
        'final_grad_lap_u_err': final_grad_lap_u_err,
        'final_bihar_u_err': final_bihar_u_err,
        'total_time_sec': total_time,
        'model_phi_0': model_phi_0,
    }


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(result_dir, exist_ok=True)

    
    configs = [
        dict(dim=3, lambda_bc=500, lambda_1=50, lambda_2=50, lambda_3=50),
        dict(dim=8, lambda_bc=1000, lambda_1=100, lambda_2=100, lambda_3=100),
        dict(dim=10, lambda_bc=9335, lambda_1=100, lambda_2=100, lambda_3=100)
    ]

    all_results = []
    for cfg in configs:
        result = run_experiment(**cfg, result_dir=result_dir, device=device)
        all_results.append(result)

       
        plot_slice(
            result['model_phi_0'],
            dim=cfg['dim'],
            result_dir=result_dir,
            config_name=result['config_name'],
            device=device,
            n_grid=100,
            fixed_val=0.5
        )

    
    summary_path = os.path.join(result_dir, 'experiment_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("MIM-b 实验汇总\n")
        f.write("=" * 70 + "\n\n")
        for r in all_results:
            f.write(f"配置: dim={r['dim']}, lambda_bc={r['lambda_bc']}, "
                    f"lambda_1={r['lambda_1']}, lambda_2={r['lambda_2']}, "
                    f"lambda_3={r['lambda_3']}\n")
            f.write(f"最后一次打印的 Loss:  {r['last_total_loss']:.6e}\n")
            f.write(f"Final Relative L2 Errors:\n")
            f.write(f"  u:       {r['final_u_err']:.6e}\n")
            f.write(f"  ∇u:      {r['final_grad_u_err']:.6e}\n")
            f.write(f"  Δu:      {r['final_lap_u_err']:.6e}\n")
            f.write(f"  ∇(Δu):   {r['final_grad_lap_u_err']:.6e}\n")
            f.write(f"  Δ^2u:    {r['final_bihar_u_err']:.6e}\n")
            f.write(f"总训练时间: {r['total_time_sec']:.2f} 秒 "
                    f"({r['total_time_sec'] / 60:.2f} 分钟)\n")
            f.write("\n" + "-" * 70 + "\n\n")

    print(f"\n实验汇总已保存到 {summary_path}")
