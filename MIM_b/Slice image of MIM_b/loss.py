import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
from scipy.stats import qmc


def u_analytic_true(x):
    """真解 u_true(x) = sum(sin(pi/2 * x_k))"""
    return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

def grad_u_analytic_true(x):
    """真解 ∇u"""
    return (torch.pi / 2) * torch.cos(torch.pi / 2 * x)

def lap_u_analytic_true(x):
    """真解 Δu = - (pi/2)^2 * u"""
    return -(torch.pi**2 / 4) * u_analytic_true(x)

def grad_lap_u_analytic_true(x):
    """真解 ∇(Δu) = - (pi/2)^3 * cos(pi/2 * x)"""
    return -(torch.pi**3 / 8) * torch.cos(torch.pi / 2 * x)

def biharmonic_u_analytic_true(x):
    """真解 Δ^2 u = (pi/2)^4 * u"""
    return (torch.pi**4 / 16) * u_analytic_true(x)


def gradient(y, x):
    """计算 y (N, 1) 对 x (N, D) 的梯度."""
    return torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True
    )[0]  # [N, D]


def divergence(y_vec, x):
    """
    计算矢量场 y_vec (N, D) 对 x (N, D) 的散度.
    div(y_vec) = sum_i (dy_vec_i / dx_i)
    """
    div = 0.0
    for i in range(x.shape[1]):  # 遍历维度
        # 计算 y_vec 的第 i 个分量对 x 的导数
        grad_yi = torch.autograd.grad(
            y_vec[:, i:i + 1], x,
            grad_outputs=torch.ones_like(y_vec[:, i:i + 1]),
            create_graph=True,
            retain_graph=True
        )[0]  # [N, D]

        # 取对角线项 d(y_vec_i) / dx_i
        div += grad_yi[:, i:i + 1]  # [N, 1]
    return div



def calculate_loss(model_phi_0, model_psi_0, model_phi_1, model_psi_1, data,
                   lambda_bc=1000.0, lambda_1=200, lambda_2=100, lambda_3=100):
    """
    计算MIM方法的损失，基于图中的公式:
    L = ||div(psi_1) - f||^2 + ||psi_1 - grad(phi_1)||^2 +
        ||phi_1 - div(psi_0)||^2 + ||psi_0 - grad(phi_0)||^2 +
        lambda * (||phi_0 - g||^2 + ||d_n(phi_0) - h||^2)
    """
    X_colloc = data.X_colloc.clone().requires_grad_(True)
    f_true = data.f_values

    X_boundary = data.X_boundary.clone().requires_grad_(True)
    N_boundary = data.N_boundary
    g_true = data.g_u_values
    h_true = data.g_dn_values  # (h=0)

    # --- 1. 内部点 (Collocation) 损失 ---
    # (对应MIM损失函数的前四项)

    # 获取所有网络在内部点的预测值
    phi_0_pred = model_phi_0(X_colloc)  # (N, 1)
    psi_0_pred = model_psi_0(X_colloc)  # (N, D)
    phi_1_pred = model_phi_1(X_colloc)  # (N, 1)
    psi_1_pred = model_psi_1(X_colloc)  # (N, D)

    # 计算所有需要的导数
    grad_phi_0 = gradient(phi_0_pred, X_colloc)  # (N, D)
    div_psi_0 = divergence(psi_0_pred, X_colloc)  # (N, 1)
    grad_phi_1 = gradient(phi_1_pred, X_colloc)  # (N, D)
    div_psi_1 = divergence(psi_1_pred, X_colloc)  # (N, 1)

    # 计算MIM的4个内部损失项
    loss_pde1 = F.mse_loss(div_psi_1, f_true)  # L1: ||div(psi_1) - f||
    loss_comp1 = F.mse_loss(psi_1_pred, grad_phi_1)  # L2: ||psi_1 - grad(phi_1)||
    loss_pde2 = F.mse_loss(phi_1_pred, div_psi_0)  # L3: ||phi_1 - div(psi_0)||
    loss_comp2 = F.mse_loss(psi_0_pred, grad_phi_0)  # L4: ||psi_0 - grad(phi_0)||

    # --- 2. 边界点 (Boundary) 损失 ---
    # (对应MIM损失函数的后两项)

    # BC 1: Dirichlet, phi_0 = g
    phi_0_pred_boundary = model_phi_0(X_boundary)
    loss_bc_u = F.mse_loss(phi_0_pred_boundary, g_true)  # L5: ||phi_0 - g||

    # BC 2: Neumann, d_n(phi_0) = h
    # d_n(phi_0) = grad(phi_0) · n
    grad_phi_0_boundary = model_psi_0(X_boundary)
    dn_phi_0_pred = torch.sum(grad_phi_0_boundary * N_boundary, dim=1, keepdim=True)
    loss_bc_dn = F.mse_loss(dn_phi_0_pred, h_true)  # L6: ||d_n(phi_0) - h||

    # --- 3. 总损失 ---
    total_loss = lambda_1 * loss_pde1 + lambda_2 * loss_comp1 + lambda_3 * loss_pde2 + loss_comp2 + \
                 (loss_bc_u * lambda_bc) + (loss_bc_dn * lambda_bc)

    return {
        "total_loss": total_loss,
        "loss_pde1_div_psi1": loss_pde1,
        "loss_comp1_psi1_grad_phi1": loss_comp1,
        "loss_pde2_phi1_div_psi0": loss_pde2,
        "loss_comp2_psi0_grad_phi0": loss_comp2,
        "loss_bc_u": loss_bc_u,
        "loss_bc_dn": loss_bc_dn
    }


def _get_test_data(dim, device, min_bound, max_bound, n_test_points):
    sampler = qmc.Sobol(d=dim, scramble=True, seed=42)
    X_test_np = sampler.random(n=n_test_points)
    X_test_0 = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    X_test = min_bound + X_test_0 * (max_bound - min_bound)
    return X_test


def calculate_relative_l2_error(model_phi_0, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    """u 的相对误差 (使用 phi_0)"""
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    model_phi_0.eval()
    with torch.no_grad():
        u_pred = model_phi_0(X_test)
        u_true = u_analytic_true(X_test)
        diff_norm = torch.norm(u_pred - u_true)
        true_norm = torch.norm(u_true)
        relative_error = diff_norm / true_norm
    model_phi_0.train()
    return relative_error.item()


def calculate_grad_u_relative_l2_error(model_psi_0, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    """∇u 的相对误差 (使用 psi_0)"""
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    model_psi_0.eval()
    with torch.no_grad():
        grad_u_pred = model_psi_0(X_test)  # MIM 直接输出梯度
        grad_u_true = grad_u_analytic_true(X_test)
        diff_norm = torch.norm(grad_u_pred - grad_u_true)
        true_norm = torch.norm(grad_u_true)
        relative_error = diff_norm / true_norm
    model_psi_0.train()
    return relative_error.item()


# --- 新增的三个误差函数 ---

def calculate_lap_u_relative_l2_error(model_phi_1, dim, device, min_bound=-1, max_bound=1, n_test_points=10000):
    """
    Δu 的相对误差
    在 MIM 中，phi_1 直接近似 Δu
    """
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    model_phi_1.eval()
    with torch.no_grad():
        lap_u_pred = model_phi_1(X_test)  # 直接预测
        lap_u_true = lap_u_analytic_true(X_test)

        diff_norm = torch.norm(lap_u_pred - lap_u_true)
        true_norm = torch.norm(lap_u_true)
        relative_error = diff_norm / true_norm
    model_phi_1.train()
    return relative_error.item()


def calculate_grad_lap_u_relative_l2_error(model_psi_1, dim, device, min_bound=-1, max_bound=1, n_test_points=10000):
    """
    ∇(Δu) 的相对误差
    在 MIM 中，psi_1 直接近似 ∇(Δu)
    """
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    model_psi_1.eval()
    with torch.no_grad():
        grad_lap_u_pred = model_psi_1(X_test)  # 直接预测
        grad_lap_u_true = grad_lap_u_analytic_true(X_test)

        diff_norm = torch.norm(grad_lap_u_pred - grad_lap_u_true)
        true_norm = torch.norm(grad_lap_u_true)
        relative_error = diff_norm / true_norm
    model_psi_1.train()
    return relative_error.item()


def calculate_biharmonic_u_relative_l2_error(model_psi_1, dim, device, min_bound=-1, max_bound=1, n_test_points=10000):
    """
    Δ^2 u 的相对误差
    在 MIM 中，Δ^2 u = div(psi_1)
    """
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    # 计算散度需要求导，所以需要 requires_grad
    X_test.requires_grad_(True)
    model_psi_1.eval()

    # 1. 前向传播得到 psi_1
    psi_1_pred = model_psi_1(X_test)

    # 2. 计算散度 div(psi_1)
    # 注意：这里不能在 torch.no_grad() 下运行，因为 divergence 使用 autograd
    biharmonic_pred = divergence(psi_1_pred, X_test)

    with torch.no_grad():
        biharmonic_true = biharmonic_u_analytic_true(X_test)

        diff_norm = torch.norm(biharmonic_pred - biharmonic_true)
        true_norm = torch.norm(biharmonic_true)
        relative_error = diff_norm / true_norm

    model_psi_1.train()
    return relative_error.item()