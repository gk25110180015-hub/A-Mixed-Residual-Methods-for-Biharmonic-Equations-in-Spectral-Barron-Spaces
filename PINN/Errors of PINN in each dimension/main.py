
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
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

if __name__ == "__main__":
    if torch.cuda.is_available():
        temp = torch.zeros(1).cuda()
        del temp
        print("CUDA 上下文已强制初始化完成。")

    DIM = 2
    N_COLLOCATION = 8000  
    N_BOUNDARY = 6000    

    HIDDEN_LAYERS = 0    
    HIDDEN_FEATURES = 200

    ADAM_LR = 1e-3
    ADAM_EPOCHS = 40000
    LBFGS_EPOCHS = 10000
    LOG_INTERVAL = 500
    activ = 'gelu'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=DIM,
        domain_bounds=(-1.0, 1.0),
        device=device)

    model_u = FFN(
        input_dim=DIM,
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

    start_time = time.time()

    print(f"\n=== Adam 优化阶段 (前 {ADAM_EPOCHS} 个 epoch) ===")
    optimizer_adam = torch.optim.Adam(model_u.parameters(), lr=ADAM_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, 'min', factor=0.5, patience=1000)

    for epoch in range(1, ADAM_EPOCHS + 1):
        model_u.train()
        optimizer_adam.zero_grad()

        losses = calculate_loss(model_u, data_generator)
        total_loss = losses["total_loss"]

        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            e_u, e_grad, e_lap, e_grad_lap, e_bihar = calculate_all_errors(model_u, DIM, device)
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
            losses_c = calculate_loss(model_u, data_generator)
            loss_c = losses_c["total_loss"]
            loss_c.backward()
            return loss_c

        total_loss = optimizer_lbfgs.step(closure)

        if current_epoch % LOG_INTERVAL == 0:
            e_u, e_grad, e_lap, e_grad_lap, e_bihar = calculate_all_errors(model_u, DIM, device)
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

    total_time = time.time() - start_time
    print(f"\n总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")

    print("\n--- Final Relative L2 Errors ---")
    final_u_err, final_grad_u_err, final_lap_u_err, final_grad_lap_u_err, final_bihar_u_err = \
        calculate_all_errors(model_u, DIM, device)
    print(f"u: {final_u_err:.2e}")
    print(f"∇u: {final_grad_u_err:.2e}")
    print(f"Δu: {final_lap_u_err:.2e}")
    print(f"∇(Δu): {final_grad_lap_u_err:.2e}")
    print(f"Δ^2u: {final_bihar_u_err:.2e}")

    result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(result_dir, exist_ok=True)

    data_to_save = np.column_stack([
        np.array(epochs_list, dtype=np.int64),
        np.array(error_u),
        np.array(error_grad_u),
        np.array(error_lap_u),
        np.array(error_grad_lap_u),
        np.array(error_biharmonic)
    ])
    header = "epoch,error_u,error_grad_u,error_lap_u,error_grad_lap_u,error_biharmonic"
    csv_path = os.path.join(result_dir, f"pinn_errors_{DIM}D_{activ}.csv")
    np.savetxt(csv_path, data_to_save, delimiter=",", header=header, comments="",
               fmt=["%d", "%.8e", "%.8e", "%.8e", "%.8e", "%.8e"])
    print(f"\n误差数据已保存到 {csv_path}")
