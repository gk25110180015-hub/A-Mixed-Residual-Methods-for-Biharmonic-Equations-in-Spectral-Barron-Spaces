
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
from data import *
from loss import *
from FFN import *
from utility import *


def generate_slice_plots(model, dim, device, result_dir, lambda_bc, activ):
    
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

    tag = f"{dim}D_lbc{lambda_bc}_{activ}"

    plot3Dsurf(X1, X2, u_pred,
               save_path=os.path.join(result_dir, f"pinn_numerical_{tag}.png"),
               tilte="")

    plot3Dsurf(X1, X2, u_true_vals,
               save_path=os.path.join(result_dir, f"pinn_true_{tag}.png"),
               tilte="")

    plot3Dsurf(X1, X2, u_error,
               save_path=os.path.join(result_dir, f"pinn_error_{tag}.png"),
               tilte="")

    print(f"切片图已保存到 {result_dir}")


def run_experiment(dim, lambda_bc, device, result_dir):
    N_COLLOCATION = 8000
    N_BOUNDARY = 6000

    HIDDEN_LAYERS = 0
    HIDDEN_FEATURES = 200

    ADAM_LR = 1e-3
    ADAM_EPOCHS = 40000
    LBFGS_EPOCHS = 10000
    LOG_INTERVAL = 500
    activ = 'relu5' 

    print(f"\n{'='*60}")
    print(f"运行配置: DIM={dim}, lambda_bc={lambda_bc}")
    print(f"{'='*60}")

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=dim,
        domain_bounds=(-1.0, 1.0),
        device=device)

    model_u = FFN(
        input_dim=dim,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES,
        activation=activ
    ).to(device).double()

    epochs_list = []
    error_u = []
    error_grad_u = []
    error_lap_u = []
    error_grad_lap_u = []
    error_biharmonic = []

    last_loss = None
    start_time = time.time()

    print(f"\n=== Adam 优化阶段 (前 {ADAM_EPOCHS} 个 epoch) ===")
    optimizer_adam = torch.optim.Adam(model_u.parameters(), lr=ADAM_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, 'min', factor=0.5, patience=1000)

    for epoch in range(1, ADAM_EPOCHS + 1):
        model_u.train()
        optimizer_adam.zero_grad()

        losses = calculate_loss(model_u, data_generator, lambda_bc=lambda_bc)
        total_loss = losses["total_loss"]

        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            e_u, e_grad, e_lap, e_grad_lap, e_bihar = calculate_all_errors(model_u, dim, device)
            elapsed = time.time() - start_time
            print(f"Epoch {epoch:6d} | Time: {elapsed:.1f}s | Loss: {total_loss:7.1e} | "
                  f"u: {e_u:6.1e} | "
                  f"∇u: {e_grad:6.1e} | "
                  f"Δu: {e_lap:6.1e} | "
                  f"∇(Δu): {e_grad_lap:6.1e} | "
                  f"Δ^2u: {e_bihar:6.1e}")
            epochs_list.append(epoch)
            error_u.append(e_u)
            error_grad_u.append(e_grad)
            error_lap_u.append(e_lap)
            error_grad_lap_u.append(e_grad_lap)
            error_biharmonic.append(e_bihar)
            last_loss = total_loss.item()

    print(f"\n=== L-BFGS 优化阶段 (后 {LBFGS_EPOCHS} 个 epoch) ===")
    optimizer_lbfgs = torch.optim.LBFGS(
    model_u.parameters(),
    lr=1.0,
    max_iter=10,              
    tolerance_grad=1e-8,      
    tolerance_change=1e-9,    
    history_size=50,          
    line_search_fn="strong_wolfe")
    for epoch in range(1, LBFGS_EPOCHS + 1):
        current_epoch = ADAM_EPOCHS + epoch

        model_u.train()

        def closure():
            optimizer_lbfgs.zero_grad()
            losses_c = calculate_loss(model_u, data_generator, lambda_bc=lambda_bc)
            loss_c = losses_c["total_loss"]
            loss_c.backward()
            return loss_c

        total_loss = optimizer_lbfgs.step(closure)

        if current_epoch % LOG_INTERVAL == 0:
            e_u, e_grad, e_lap, e_grad_lap, e_bihar = calculate_all_errors(model_u, dim, device)
            elapsed = time.time() - start_time
            loss_val = total_loss.item() if total_loss is not None else float('nan')
            print(f"Epoch {current_epoch:6d} | Time: {elapsed:.1f}s | Loss: {loss_val:7.1e} | "
                  f"u: {e_u:6.1e} | "
                  f"∇u: {e_grad:6.1e} | "
                  f"Δu: {e_lap:6.1e} | "
                  f"∇(Δu): {e_grad_lap:6.1e} | "
                  f"Δ^2u: {e_bihar:6.1e}")
            epochs_list.append(current_epoch)
            error_u.append(e_u)
            error_grad_u.append(e_grad)
            error_lap_u.append(e_lap)
            error_grad_lap_u.append(e_grad_lap)
            error_biharmonic.append(e_bihar)
            last_loss = total_loss.item()



    total_time = time.time() - start_time
    print(f"\n总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")

    print("\n--- Final Relative L2 Errors ---")
    final_u_err, final_grad_u_err, final_lap_u_err, final_grad_lap_u_err, final_bihar_u_err = \
        calculate_all_errors(model_u, dim, device)
    print(f"u: {final_u_err:.2e}")
    print(f"∇u: {final_grad_u_err:.2e}")
    print(f"Δu: {final_lap_u_err:.2e}")
    print(f"∇(Δu): {final_grad_lap_u_err:.2e}")
    print(f"Δ^2u: {final_bihar_u_err:.2e}")

   
    data_to_save = np.column_stack([
        np.array(epochs_list, dtype=np.int64),
        np.array(error_u),
        np.array(error_grad_u),
        np.array(error_lap_u),
        np.array(error_grad_lap_u),
        np.array(error_biharmonic)
    ])
    header = "epoch,error_u,error_grad_u,error_lap_u,error_grad_lap_u,error_biharmonic"
    csv_path = os.path.join(result_dir, f"pinn_errors_{dim}D_lbc{lambda_bc}_{activ}.csv")
    np.savetxt(csv_path, data_to_save, delimiter=",", header=header, comments="",
               fmt=["%d", "%.8e", "%.8e", "%.8e", "%.8e", "%.8e"])
    print(f"\n误差数据已保存到 {csv_path}")

   
    generate_slice_plots(model_u, dim, device, result_dir, lambda_bc, activ)

    return {
        "dim": dim,
        "lambda_bc": lambda_bc,
        "last_loss": last_loss,
        "total_time": total_time,
        "final_u_err": final_u_err,
        "final_grad_u_err": final_grad_u_err,
        "final_lap_u_err": final_lap_u_err,
        "final_grad_lap_u_err": final_grad_lap_u_err,
        "final_bihar_u_err": final_bihar_u_err,
    }


if __name__ == "__main__":
    if torch.cuda.is_available():
        temp = torch.zeros(1).cuda()
        del temp
        print("CUDA 上下文已强制初始化完成。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(result_dir, exist_ok=True)

    
    configs = [(3,700),(8,1500),(10, 9335)]
    all_results = []

    for dim, lambda_bc in configs:
        result = run_experiment(dim, lambda_bc, device, result_dir)
        all_results.append(result)

   
    summary_path = os.path.join(result_dir, "pinn_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("PINN 实验汇总\n")
        f.write("=" * 60 + "\n\n")
        for r in all_results:
            f.write(f"配置: DIM={r['dim']}, lambda_bc={r['lambda_bc']}\n")
            f.write(f"总训练时间: {r['total_time']:.2f} 秒 ({r['total_time']/60:.2f} 分钟)\n")
            f.write(f"最后一次打印的 Loss: {r['last_loss']:.6e}\n")
            f.write("Final Relative L2 Errors:\n")
            f.write(f"  u:       {r['final_u_err']:.2e}\n")
            f.write(f"  ∇u:      {r['final_grad_u_err']:.2e}\n")
            f.write(f"  Δu:      {r['final_lap_u_err']:.2e}\n")
            f.write(f"  ∇(Δu):   {r['final_grad_lap_u_err']:.2e}\n")
            f.write(f"  Δ^2u:    {r['final_bihar_u_err']:.2e}\n")
            f.write("\n" + "-" * 60 + "\n\n")
    print(f"\n实验汇总已保存到 {summary_path}")
