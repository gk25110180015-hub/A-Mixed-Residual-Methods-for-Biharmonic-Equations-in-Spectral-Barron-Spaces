import os
import matplotlib.pyplot as plt
import torch
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
import random
random.seed(42)  # 设置随机种子
np.random.seed(42)

# PyTorch 随机数（CPU）
torch.manual_seed(42)

# 如果使用 GPU，还要设置 GPU 随机数
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)  # 如果有多个 GPU

# 确保 cudnn 的确定性（在卷积等操作中）
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def compute_mu(model, n_grid=64, n_iter=5, device='cpu'):
    """
    Implements the Power Iteration algorithm from the image to find mu.

    T_h is the model.
    The term (J_T(psi))^T T(psi) is computed as the gradient of
    L = 0.5 * ||T(psi)||^2 with respect to the input psi.
    """
    print(f"Starting Power Iteration for mu calculation (n_iter={n_iter})...")

    # Set model to evaluation mode (we are not training parameters)
    model.eval()

    # 1. Start with a random psi_0
    # psi must require gradients to compute grad_psi(L)
    psi = torch.randn(1, 1, n_grid, n_grid, device=device)

    # 2. Loop for i = 0 to 4 (5 iterations)
    for i in range(n_iter):
        # Ensure psi is a leaf tensor and requires grad for this iteration
        psi = psi.detach().requires_grad_(True)

        # Calculate T_h(psi_i)
        output = model(psi)

        # Define the scalar loss L = 0.5 * ||T_h(psi)||^2
        loss = 0.5 * torch.sum(output ** 2)

        # Calculate g = grad_psi(L) = (J_T(psi))^T T(psi)
        # We use torch.autograd.grad for a clean, optimizer-free gradient calculation
        # This returns a tuple, so we take the first element [0]
        g = torch.autograd.grad(loss, psi, create_graph=False)[0]

        # Calculate the norm: ||g||
        g_norm = torch.norm(g)

        # Handle potential division by zero
        if g_norm < 1e-20:
            print(f"Warning: Gradient norm is near zero at iteration {i}. Stopping.")
            break

        # Update psi: psi_{i+1} = g / ||g||
        # This psi becomes the input for the next iteration
        psi = g / g_norm

        if (i + 1) % 1 == 0:
            print(f"  Iteration {i + 1}/{n_iter}, Norm: {g_norm:.4e}")

    # 3. Calculate mu using the final psi (which is psi_5)
    print("Loop finished. Calculating final mu...")

    # Ensure the final psi requires grad for the last step
    psi_final = psi.detach().requires_grad_(True)

    # Re-compute the gradient term one last time for psi_5
    output_final = model(psi_final)
    loss_final = 0.5 * torch.sum(output_final ** 2)
    g_final = torch.autograd.grad(loss_final, psi_final, create_graph=False)[0]

    # Calculate || (J_T(psi_5))^T T(psi_5) ||
    norm_final = torch.norm(g_final)

    if norm_final < 1e-20:
        print("Error: Final norm is zero, mu is undefined.")
        return float('inf')

    # Calculate mu
    mu = 3.0 / (4.0 * norm_final)
    print(mu)

    return mu.item()


def plotgraph(u,Ku,pred,save_path=None):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1);
    plt.imshow(u.squeeze(), cmap='viridis');
    plt.title('Input u')
    plt.subplot(1, 3, 2);
    plt.imshow(Ku.squeeze(), cmap='viridis');
    plt.title('True K u')
    plt.subplot(1, 3, 3);
    plt.imshow(pred, cmap='viridis');
    plt.title('Predicted')
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到 {save_path}")
    else:
        plt.show()
    plt.close()
    return

def plotcurve(history,xlable='Iteration',ylable='Residual norm (scale)',title='Landweber Convergence Curve',save_path=None):
    plt.figure(figsize=(6, 4))
    plt.plot(history, 'b-', linewidth=2)
    plt.xlabel(xlable, fontsize=12)
    plt.ylabel(ylable, fontsize=12)
    plt.title(title)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到 {save_path}")
    else:
        plt.show()
    plt.close()
    return


def plot3Dsurf(X,Y,Z,save_path=None,tilte=''):#若区域特殊，可令Z在区域之外为np.nan
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis')

    # 添加颜色条
    fig.colorbar(surf)
    ax.set_xlabel('x-axis')
    ax.set_ylabel('y-axis')
    ax.set_zlabel('z-axis')
    if tilte:
        ax.set_title(tilte)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到 {save_path}")
        plt.close()
    else:
        plt.show()

    return


def ture_solution(x,y):
    return np.sin((np.pi/2)*x)+np.sin((np.pi/2)*y)

def true_solution(X):
    """
    计算任意维度的真解: u(x) = sum(sin(pi/2 * x_i))

    参数:
        X: numpy array, 形状为 (N, d)
           N 是采样点个数, d 是维度
    返回:
        res: numpy array, 形状为 (N,)
    """

    temp = np.sin((np.pi / 2) * X)

    # keepdims=True 保证输出形状是 (N, 1) 而不是 (N,)，方便后续矩阵运算
    res = np.sum(temp, axis=-1, keepdims=True)

    return res


def plot_slice(model_phi_0, dim, result_dir, config_name, device, n_grid=100, fixed_val=0.5):
    """
    绘制数值解、真解和逐点误差的切片图。

    在 x1-x2 平面上采样，固定其余维度 x3~x_dim 为 fixed_val。

    参数:
        model_phi_0: 训练好的 phi_0 模型 (近似 u)
        dim: 问题维度
        result_dir: 结果保存目录
        config_name: 配置名称 (用于文件名和标题)
        device: torch 设备
        n_grid: x1/x2 各方向网格点数
        fixed_val: 固定维度的取值
    """
    model_phi_0.eval()

    x1_vals = np.linspace(-1.0, 1.0, n_grid)
    x2_vals = np.linspace(-1.0, 1.0, n_grid)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)  # 均为 (n_grid, n_grid)

    x1_flat = X1.flatten()
    x2_flat = X2.flatten()
    n_points = len(x1_flat)

    X_input = np.full((n_points, dim), fixed_val, dtype=np.float64)
    X_input[:, 0] = x1_flat
    X_input[:, 1] = x2_flat

    X_tensor = torch.tensor(X_input, dtype=torch.float64, device=device)

    with torch.no_grad():
        u_pred_flat = model_phi_0(X_tensor).cpu().numpy().flatten()

    u_true_flat = true_solution(X_input).flatten()
    u_error_flat = u_true_flat - u_pred_flat

    U_pred = u_pred_flat.reshape(n_grid, n_grid)
    U_true = u_true_flat.reshape(n_grid, n_grid)
    U_error = u_error_flat.reshape(n_grid, n_grid)

    fig = plt.figure(figsize=(18, 5))

    data_list = [U_pred, U_true, U_error]
    cmaps = ['viridis', 'viridis', 'viridis']

    for k, (data, cmap) in enumerate(zip(data_list, cmaps)):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        surf = ax.plot_surface(X1, X2, data, cmap=cmap, linewidth=0, antialiased=True)
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_zlabel('u')
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)

    plt.tight_layout()

    save_path = os.path.join(result_dir, f'slice_{config_name}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"切片图已保存到 {save_path}")