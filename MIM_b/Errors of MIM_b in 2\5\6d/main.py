
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 固定使用第二块物理 A100；进程内映射为 cuda:0

import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time
import pandas as pd
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
from data import *
from loss import *
from FFN import *
from compiled_adam import CompiledMIMAdamLoss
from fused_lbfgs import FusedMIMLBFGSEvaluator
from utility import *

if __name__ == "__main__":

    DIM = 8
    N_COLLOCATION = 8000   # 内部点
    N_BOUNDARY = 6000      # 边界点

    HIDDEN_LAYERS = 0      # 单隐藏层 (input->200->output)
    HIDDEN_FEATURES = 200

    LEARNING_RATE = 1e-3
    EPOCHS_ADAM = 40000    # Adam 阶段
    EPOCHS_LBFGS = 10000   # L-BFGS 阶段
    LOG_INTERVAL = 500
    activ = 'relu5'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=DIM,
        domain_bounds=(-1.0, 1.0),
        device=device,
        dtype=torch.float32,
    )

    # Adam 阶段使用 FP32/TF32，L-BFGS 前再切换到 FP64。

    # phi_0 ~ u (标量场, output_dim=1)
    model_phi_0 = FFN(
        input_dim=DIM,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES, activation=activ
    ).to(device)

    # psi_0 ~ grad(u) (矢量场, output_dim=DIM)
    model_psi_0 = FFN(
        input_dim=DIM,
        output_dim=DIM,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES, activation=activ
    ).to(device)

    # phi_1 ~ Delta(u) (标量场, output_dim=1)
    model_phi_1 = FFN(
        input_dim=DIM,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES, activation=activ
    ).to(device)

    # psi_1 ~ grad(Delta(u)) (矢量场, output_dim=DIM)
    model_psi_1 = FFN(
        input_dim=DIM,
        output_dim=DIM,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES, activation=activ
    ).to(device)

    params = list(model_phi_0.parameters()) + list(model_psi_0.parameters()) + \
             list(model_phi_1.parameters()) + list(model_psi_1.parameters())

    # 误差记录列表
    epoch_records = []
    error_u = []
    error_grad_u = []
    error_lap_u = []
    error_grad_lap_u = []
    error_biharmonic = []

    start_time = time.time()

    # ===== 阶段一: Adam 优化器 (前 15000 epochs) =====
    optimizer_adam = torch.optim.Adam(
        params, lr=LEARNING_RATE, fused=(device.type == "cuda")
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, 'min', factor=0.5, patience=1000)
    adam_loss_evaluator = CompiledMIMAdamLoss(data_generator)
    print(f"Adam 损失后端: {adam_loss_evaluator.backend}")

    print(f"\n===== 阶段一: Adam 优化器 (epochs 1 ~ {EPOCHS_ADAM}) =====")
    for epoch in range(1, EPOCHS_ADAM + 1):

        model_phi_0.train()
        model_psi_0.train()
        model_phi_1.train()
        model_psi_1.train()

        optimizer_adam.zero_grad(set_to_none=True)

        losses = adam_loss_evaluator(
            model_phi_0, model_psi_0, model_phi_1, model_psi_1,
        )
        total_loss = losses["total_loss"]

        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            u_rel_err, grad_u_rel_err, lap_u_rel_err, grad_lap_u_rel_err, bihar_u_rel_err = (
                calculate_all_relative_l2_errors(
                    model_phi_0, model_psi_0, model_phi_1, model_psi_1, DIM, device
                )
            )

            print(f"Epoch {epoch:6d} | L_tot: {total_loss:7.1e} | "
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

    # ===== 精度切换: 释放 Adam 状态并以 FP64 运行 L-BFGS =====
    del optimizer_adam, scheduler, adam_loss_evaluator
    clear_test_data_cache()
    model_phi_0.double(); model_psi_0.double()
    model_phi_1.double(); model_psi_1.double()
    data_generator.to(dtype=torch.float64)
    params = list(model_phi_0.parameters()) + list(model_psi_0.parameters()) + \
             list(model_phi_1.parameters()) + list(model_psi_1.parameters())

    # ===== 阶段二: L-BFGS 优化器 (后 10000 epochs) =====
    optimizer_lbfgs = torch.optim.LBFGS(
    params,
    lr=1.0,
    max_iter=10,              # 【关键修改】从 20 降到 10
    tolerance_grad=1e-8,      # 【关键修改】从 1e-11 放宽到 1e-8
    tolerance_change=1e-9,    # 【关键修改】从 1e-11 放宽到 1e-9
    history_size=50,          # 【关键修改】从 100 降到 50
    line_search_fn="strong_wolfe"
)
    lbfgs_evaluator = FusedMIMLBFGSEvaluator(data_generator)
    print(f"L-BFGS 梯度后端: {lbfgs_evaluator.backend}")

    print(f"\n===== 阶段二: L-BFGS 优化器 (epochs {EPOCHS_ADAM + 1} ~ {EPOCHS_ADAM + EPOCHS_LBFGS}) =====")
    for epoch in range(EPOCHS_ADAM + 1, EPOCHS_ADAM + EPOCHS_LBFGS + 1):

        model_phi_0.train()
        model_psi_0.train()
        model_phi_1.train()
        model_psi_1.train()

        def closure():
            optimizer_lbfgs.zero_grad(set_to_none=True)
            return lbfgs_evaluator.value_and_set_grad(
                model_phi_0, model_psi_0, model_phi_1, model_psi_1,
            )

        total_loss = optimizer_lbfgs.step(closure)

        if epoch % LOG_INTERVAL == 0:
            u_rel_err, grad_u_rel_err, lap_u_rel_err, grad_lap_u_rel_err, bihar_u_rel_err = (
                calculate_all_relative_l2_errors(
                    model_phi_0, model_psi_0, model_phi_1, model_psi_1, DIM, device
                )
            )

            print(f"Epoch {epoch:6d} | L_tot: {total_loss:7.1e} | "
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

    # --- 最终误差 ---
    print("\n--- Final Relative L2 Errors ---")
    final_u_err, final_grad_u_err, final_lap_u_err, final_grad_lap_u_err, final_bihar_u_err = (
        calculate_all_relative_l2_errors(
            model_phi_0, model_psi_0, model_phi_1, model_psi_1, DIM, device
        )
    )

    print(f"u:       {final_u_err:.6e}")
    print(f"∇u:      {final_grad_u_err:.6e}")
    print(f"Δu:      {final_lap_u_err:.6e}")
    print(f"∇(Δu):   {final_grad_lap_u_err:.6e}")
    print(f"Δ^2u:    {final_bihar_u_err:.6e}")
    print(f"\n总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")

    # --- 导出误差数据到 CSV ---
    result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(result_dir, exist_ok=True)

    df = pd.DataFrame({
        'epoch': epoch_records,
        'error_u': error_u,
        'error_grad_u': error_grad_u,
        'error_lap_u': error_lap_u,
        'error_grad_lap_u': error_grad_lap_u,
        'error_biharmonic': error_biharmonic,
        'training_time_s': round(total_time, 2),
        'training_time_min': round(total_time / 60, 2),
    })
    csv_path = os.path.join(result_dir, f'mim_b_errors_{DIM}D_{activ}.csv')
    df.to_csv(csv_path, index=False)
    print(f"误差数据已保存到 {csv_path}")

    np.save(os.path.join(result_dir, "mim_u.npy"), np.array(error_u))
    np.save(os.path.join(result_dir, "mim_grad_u.npy"), np.array(error_grad_u))
    np.save(os.path.join(result_dir, "mim_lap_u.npy"), np.array(error_lap_u))
    np.save(os.path.join(result_dir, "mim_grad_lap_u.npy"), np.array(error_grad_lap_u))
    np.save(os.path.join(result_dir, "mim_biharmonic.npy"), np.array(error_biharmonic))
