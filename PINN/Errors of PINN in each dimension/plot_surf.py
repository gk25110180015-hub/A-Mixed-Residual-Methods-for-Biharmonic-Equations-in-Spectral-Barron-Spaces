

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

torch.set_default_dtype(torch.float64)

from FFN import FFN


plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


DIM        = 8
ACTIV      = "relu3"
LAMBDA_BC  = 1000
HIDDEN_LAYERS   = 3
HIDDEN_FEATURES = 64

FIXED_VAL  = 0.5   
N_GRID     = 60    

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULT_DIR      = os.path.join(BASE_DIR, "result")



def u_true_np(X: np.ndarray) -> np.ndarray:
    """u(x) = sum_k sin(pi/2 * x_k)，X shape: (N, D)"""
    return np.sum(np.sin(np.pi / 2 * X), axis=1)


def load_model(ckpt_path: str, device: torch.device) -> FFN:
    ckpt = torch.load(ckpt_path, map_location=device)
    model = FFN(
        input_dim=ckpt["dim"],
        output_dim=1,
        hidden_layers=ckpt["hidden_layers"],
        hidden_features=ckpt["hidden_features"],
        activation=ckpt["activ"],
    ).to(device).double()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"模型已从 {ckpt_path} 加载 "
          f"(dim={ckpt['dim']}, activ={ckpt['activ']}, lambda_bc={ckpt['lambda_bc']})")
    return model


def build_grid(dim: int, n_grid: int, fixed_val: float):
    
    x1 = np.linspace(-1.0, 1.0, n_grid)
    x2 = np.linspace(-1.0, 1.0, n_grid)
    X1, X2 = np.meshgrid(x1, x2)

    n_pts = n_grid * n_grid
    X_input = np.full((n_pts, dim), fixed_val)
    X_input[:, 0] = X1.ravel()
    X_input[:, 1] = X2.ravel()
    return X1, X2, X_input


def predict(model: FFN, X_input: np.ndarray, device: torch.device) -> np.ndarray:
    X_t = torch.tensor(X_input, dtype=torch.float64, device=device)
    with torch.no_grad():
        u = model(X_t).cpu().numpy().ravel()
    return u


def save_surf(X1, X2, Z, title: str, save_path: str,
              elev: float = 30, azim: float = -60):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X1, X2, Z, cmap="viridis", linewidth=0, antialiased=True)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    ax.set_xlabel("$x_1$", fontsize=12)
    ax.set_ylabel("$x_2$", fontsize=12)
    ax.set_zlabel("$u$",    fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    
    ckpt_name = f"pinn_model_{DIM}D_{ACTIV}_lbc{LAMBDA_BC}.pt"
    ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_name)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"找不到模型权重文件: {ckpt_path}\n"
            f"请先运行 tune.py 完成训练，模型将自动保存到 checkpoints/ 目录。"
        )

    model = load_model(ckpt_path, device)

    
    fixed_str = f"x3~x{DIM}={FIXED_VAL}"
    print(f"\n构建切片网格 ({N_GRID}×{N_GRID})，固定 {fixed_str} ...")
    X1, X2, X_input = build_grid(DIM, N_GRID, FIXED_VAL)

    
    u_true  = u_true_np(X_input).reshape(N_GRID, N_GRID)
    u_pred  = predict(model, X_input, device).reshape(N_GRID, N_GRID)
    u_error = np.abs(u_pred - u_true)

    max_err = u_error.max()
    rel_err = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    print(f"最大逐点误差: {max_err:.4e}   相对 L2 误差: {rel_err:.4e}")

    
    os.makedirs(RESULT_DIR, exist_ok=True)
    tag = f"{DIM}D_{ACTIV}_lbc{LAMBDA_BC}"

    print("\n保存三维切片图 ...")
    save_surf(X1, X2, u_true,
              title=f"真解  ({DIM}D, {fixed_str})",
              save_path=os.path.join(RESULT_DIR, f"pinn_surf_true_{tag}.png"))

    save_surf(X1, X2, u_pred,
              title=f"PINN 数值解  ({DIM}D, {fixed_str})",
              save_path=os.path.join(RESULT_DIR, f"pinn_surf_numerical_{tag}.png"))

    save_surf(X1, X2, u_error,
              title=f"逐点误差 |u_pred − u_true|  ({DIM}D, {fixed_str})",
              save_path=os.path.join(RESULT_DIR, f"pinn_surf_error_{tag}.png"),
              elev=25, azim=-50)

    print(f"\n全部图像已保存到 {RESULT_DIR}")


if __name__ == "__main__":
    main()
