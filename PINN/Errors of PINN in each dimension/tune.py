import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import csv
import time
import torch
import numpy as np

torch.set_default_dtype(torch.float64)

from data import BiharmonicPINNDataGenerator
from loss import calculate_loss, calculate_all_errors
from FFN import FFN

ACTIVATIONS = ["relu5"]
CONFIGS = [
    (2,600),(5,800),(6,1000),(8,1500),(10, 9335)
]

N_COLLOCATION  = 8000
N_BOUNDARY     = 6000
HIDDEN_LAYERS  = 0
HIDDEN_FEATURES = 200
ADAM_LR        = 1e-3
ADAM_EPOCHS    = 40000
LBFGS_EPOCHS   = 10000
LOG_INTERVAL   = 500


def run_single(dim, lambda_bc, activ, device, result_dir, checkpoints_dir=None):
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    tag = f"activ={activ}  dim={dim}  lambda_bc={lambda_bc}"
    print(f"\n{'='*65}")
    print(f"  {tag}")
    print(f"{'='*65}")

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=dim,
        domain_bounds=(-1.0, 1.0),
        device=device,
    )

    model_u = FFN(
        input_dim=dim,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES,
        activation=activ,
    ).to(device).double()

    epochs_list, error_u_list     = [], []
    error_grad_u_list             = []
    error_lap_u_list              = []
    error_grad_lap_u_list         = []
    error_biharmonic_list         = []

    last_losses = {}       

    start_time = time.time()

    
    print(f"\n=== Adam 优化阶段 (前 {ADAM_EPOCHS} 个 epoch) ===")
    optimizer_adam = torch.optim.Adam(model_u.parameters(), lr=ADAM_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_adam, "min", factor=0.5, patience=1000
    )

    for epoch in range(1, ADAM_EPOCHS + 1):
        model_u.train()
        optimizer_adam.zero_grad()

        losses = calculate_loss(model_u, data_generator, lambda_bc=lambda_bc)
        total_loss = losses["total_loss"]

        total_loss.backward()
        optimizer_adam.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            e_u, e_grad, e_lap, e_grad_lap, e_bihar = \
                calculate_all_errors(model_u, dim, device)
            elapsed = time.time() - start_time

            print(
                f"Epoch {epoch:6d} | Time: {elapsed:.1f}s | "
                f"Loss: {total_loss:7.1e} | "
                f"u: {e_u:6.1e} | ∇u: {e_grad:6.1e} | "
                f"Δu: {e_lap:6.1e} | ∇(Δu): {e_grad_lap:6.1e} | "
                f"Δ^2u: {e_bihar:6.1e}"
            )

            epochs_list.append(epoch)
            error_u_list.append(e_u)
            error_grad_u_list.append(e_grad)
            error_lap_u_list.append(e_lap)
            error_grad_lap_u_list.append(e_grad_lap)
            error_biharmonic_list.append(e_bihar)

            last_losses = {
                "total_loss": total_loss.item(),
                "loss_pde":   losses["loss_pde"].item(),
                "loss_bc_u":  losses["loss_bc_u"].item(),
                "loss_bc_dn": losses["loss_bc_dn"].item(),
            }

    
    print(f"\n=== L-BFGS 优化阶段 (后 {LBFGS_EPOCHS} 个 epoch) ===")
    optimizer_lbfgs = torch.optim.LBFGS(
        model_u.parameters(),
        lr=1.0,
        max_iter=10,
        tolerance_grad=1e-8,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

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
            e_u, e_grad, e_lap, e_grad_lap, e_bihar = \
                calculate_all_errors(model_u, dim, device)
            elapsed = time.time() - start_time
            loss_val = total_loss.item() if total_loss is not None else float("nan")

            print(
                f"Epoch {current_epoch:6d} | Time: {elapsed:.1f}s | "
                f"Loss: {loss_val:7.1e} | "
                f"u: {e_u:6.1e} | ∇u: {e_grad:6.1e} | "
                f"Δu: {e_lap:6.1e} | ∇(Δu): {e_grad_lap:6.1e} | "
                f"Δ^2u: {e_bihar:6.1e}"
            )

            epochs_list.append(current_epoch)
            error_u_list.append(e_u)
            error_grad_u_list.append(e_grad)
            error_lap_u_list.append(e_lap)
            error_grad_lap_u_list.append(e_grad_lap)
            error_biharmonic_list.append(e_bihar)

            if total_loss is not None:
                last_losses = {
                    "total_loss": loss_val,
                    "loss_pde":   last_losses.get("loss_pde",   float("nan")),
                    "loss_bc_u":  last_losses.get("loss_bc_u",  float("nan")),
                    "loss_bc_dn": last_losses.get("loss_bc_dn", float("nan")),
                }

    total_time = time.time() - start_time
    print(f"\n总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")

    
    print("\n--- Final Relative L2 Errors ---")
    final_u, final_grad_u, final_lap_u, final_grad_lap_u, final_bihar = \
        calculate_all_errors(model_u, dim, device)
    print(f"u:        {final_u:.2e}")
    print(f"∇u:       {final_grad_u:.2e}")
    print(f"Δu:       {final_lap_u:.2e}")
    print(f"∇(Δu):    {final_grad_lap_u:.2e}")
    print(f"Δ^2u:     {final_bihar:.2e}")

    
    data_to_save = np.column_stack([
        np.array(epochs_list, dtype=np.int64),
        np.array(error_u_list),
        np.array(error_grad_u_list),
        np.array(error_lap_u_list),
        np.array(error_grad_lap_u_list),
        np.array(error_biharmonic_list),
    ])
    header = "epoch,error_u,error_grad_u,error_lap_u,error_grad_lap_u,error_biharmonic"
    csv_path = os.path.join(result_dir, f"pinn_errors_{dim}D_{activ}.csv")
    np.savetxt(
        csv_path, data_to_save, delimiter=",",
        header=header, comments="",
        fmt=["%d", "%.8e", "%.8e", "%.8e", "%.8e", "%.8e"],
    )
    print(f"\n误差数据已保存到 {csv_path}")

    
    if checkpoints_dir is not None:
        os.makedirs(checkpoints_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoints_dir, f"pinn_model_{dim}D_{activ}_lbc{lambda_bc}.pt")
        torch.save({
            "model_state_dict": model_u.state_dict(),
            "dim": dim,
            "activ": activ,
            "lambda_bc": lambda_bc,
            "hidden_layers": HIDDEN_LAYERS,
            "hidden_features": HIDDEN_FEATURES,
            "adam_epochs": ADAM_EPOCHS,
            "lbfgs_epochs": LBFGS_EPOCHS,
        }, ckpt_path)
        print(f"模型权重已保存到 {ckpt_path}")

    return {
        "activ":               activ,
        "dim":                 dim,
        "lambda_bc":           lambda_bc,
        # 最后一次打印的 Loss
        "last_total_loss":     last_losses.get("total_loss", float("nan")),
        "last_loss_pde":       last_losses.get("loss_pde",   float("nan")),
        "last_loss_bc_u":      last_losses.get("loss_bc_u",  float("nan")),
        "last_loss_bc_dn":     last_losses.get("loss_bc_dn", float("nan")),
        # Final Relative L2 Errors
        "final_err_u":         final_u,
        "final_err_grad_u":    final_grad_u,
        "final_err_lap_u":     final_lap_u,
        "final_err_grad_lap_u": final_grad_lap_u,
        "final_err_biharmonic": final_bihar,
        # 训练时间
        "total_time_s":        total_time,
        "total_time_min":      total_time / 60,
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
    checkpoints_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

    all_results = []
    for activ in ACTIVATIONS:
        for dim, lambda_bc in CONFIGS:
            result = run_single(dim, lambda_bc, activ, device, result_dir, checkpoints_dir)
            all_results.append(result)

    
    summary_path = os.path.join(result_dir, "pinn_tuning_summary.csv")
    fieldnames = [
        "activ", "dim", "lambda_bc",
        "last_total_loss", "last_loss_pde", "last_loss_bc_u", "last_loss_bc_dn",
        "final_err_u", "final_err_grad_u", "final_err_lap_u",
        "final_err_grad_lap_u", "final_err_biharmonic",
        "total_time_s", "total_time_min",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n\n{'='*65}")
    print(f"  全部 {len(all_results)} 组实验完成！")
    print(f"  汇总结果 → {summary_path}")
    print(f"{'='*65}")
