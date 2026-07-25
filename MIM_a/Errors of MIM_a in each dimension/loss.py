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

# --- 新增: 真解的梯度 ---
def grad_u_analytic_true(x):
    """
    真解的梯度 ∇u_true(x)
    u_true(x) = sum(sin(pi/2 * x_k))
    (∇u_true(x))_i = pi/2 * cos(pi/2 * x_i)
    """
    # x shape is (N, D)
    # result shape is (N, D)
    return (torch.pi / 2) * torch.cos(torch.pi / 2 * x)

def lap_u_analytic_true(x):
    """
    真解拉普拉斯 Δu = - (pi/2)^2 * u
    """
    return -(torch.pi**2 / 4) * u_analytic_true(x)

def grad_lap_u_analytic_true(x):
    """
    真解 ∇(Δu) = - (pi/2)^3 * cos(pi/2 * x)
    """
    return -(torch.pi**3 / 8) * torch.cos(torch.pi / 2 * x)

def biharmonic_u_analytic_true(x):
    """
    真解 Δ^2 u = (pi/2)^4 * u
    """
    return (torch.pi**4 / 16) * u_analytic_true(x)

# --- 新增: 梯度辅助函数 ---
def gradient(y, x, create_graph=True):
    """计算 y (N, 1) 对 x (N, D) 的梯度."""
    grad_y = torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=create_graph # 保持与 create_graph 一致
    )[0]  # [N, D]
    return grad_y
def laplacian(y, x, create_graph=True):
    """计算 y 对 x 的拉普拉斯: div(grad(y))"""
    # 第一次求导: grad_y = dy/dx
    grad_y = torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),# grad_outputs 必须与 y 具有相同的形状
        create_graph=create_graph,
        retain_graph=True
    )[0]  # [N, D]
    # 第二次求导: 散度
    # 我们需要计算 d(grad_y[:,i]) / dx_i 并求和
    div = 0.0
    for i in range(x.shape[1]):  # 遍历维度
        # grad_y[:, i:i+1] 是梯度的第 i 个分量 [N, 1]
        # 计算这个分量对 x 导数
        grad_grad_i = torch.autograd.grad(
            grad_y[:, i:i + 1], x,
            grad_outputs=torch.ones_like(grad_y[:, i:i + 1]),
            create_graph=create_graph,
            retain_graph=True
        )[0]  # [N, D]
        # 对角线项: d/dx_i (dy/dx_i)
        div += grad_grad_i[:, i:i + 1]  # [N, 1]

    return div


def calculate_loss(model_u, model_p, data, lambda_bc_u=1000.0, lambda_bc_dn=1000.0, lambda_pde1=100.0):
    """
    计算四个损失项,Loss = ||Δp - f|| + ||p - Δu|| + ||u - g||^2 + ||∂n(u) - h||^2
    对所有项都使用MSE (L2范数)
    lambda_pde1, lambda_bc_u, lambda_bc_dn 分别控制 loss_pde1、边界函数值、方向导数损失的权重。
    """
    X_colloc = data.X_colloc.detach().requires_grad_(True)
    f_true = data.f_values

    X_boundary = data.X_boundary.detach().requires_grad_(True)
    N_boundary = data.N_boundary
    g_true = data.g_u_values
    h_true = data.g_dn_values

    p_pred_colloc = model_p(X_colloc)
    u_pred_colloc = model_u(X_colloc)

    lap_p_pred = laplacian(p_pred_colloc, X_colloc)
    lap_u_pred = laplacian(u_pred_colloc, X_colloc)

    # loss1: ||Δp - f||^2
    loss_pde1 = F.mse_loss(lap_p_pred, f_true)

    # loss2: ||p - Δu||^2
    loss_pde2 = F.mse_loss(p_pred_colloc, lap_u_pred)

    u_pred_boundary = model_u(X_boundary)

    # loss3: ||u - g||^2
    loss_bc_u = F.mse_loss(u_pred_boundary, g_true)
    # 计算法向导数 ∂n(u)
    #  ∇u
    grad_u_boundary = torch.autograd.grad(
        u_pred_boundary, X_boundary,
        grad_outputs=torch.ones_like(u_pred_boundary),
        create_graph=True,
        retain_graph=True
    )[0]
    # ∂n(u) = ∇u · n (逐行点积)
    dn_u_pred = torch.sum(grad_u_boundary * N_boundary, dim=1, keepdim=True)
    # loss 4: ||∂n(u) - h||^2 (其中 h=0)
    loss_bc_dn = F.mse_loss(dn_u_pred, h_true)

    total_loss =  loss_pde1 +lambda_pde1 * loss_pde2 + (loss_bc_u * lambda_bc_u) + (loss_bc_dn * lambda_bc_dn)

    return {
        "total_loss": total_loss,
        "loss_pde1_lap_p": loss_pde1,
        "loss_pde2_p_lap_u": loss_pde2,
        "loss_bc_u": loss_bc_u,
        "loss_bc_dn": loss_bc_dn
    }


from scipy.stats import qmc


# --- 误差计算函数 ---

def _get_test_data(dim, device, min_bound, max_bound, n_test_points):
    sampler = qmc.LatinHypercube(d=dim, seed=42)
    X_test_np = sampler.random(n=n_test_points)
    X_test_0 = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    X_test = min_bound + X_test_0 * (max_bound - min_bound)
    return X_test


def get_error_test_data(dim, device, min_bound=-1, max_bound=1, n_test_points=100000, n_biharmonic_points=10000):
    return {
        "main": _get_test_data(dim, device, min_bound, max_bound, n_test_points),
        "biharmonic": _get_test_data(dim, device, min_bound, max_bound, n_biharmonic_points),
    }


def _relative_l2(diff, true):
    return (torch.norm(diff) / torch.norm(true)).item()


def calculate_all_relative_l2_errors(model_u, model_p, dim, device, min_bound=-1, max_bound=1,
                                     n_test_points=100000, n_biharmonic_points=10000, test_data=None):
    """一次性计算所有监控误差，避免每个指标重复生成测试点。"""
    if test_data is None:
        test_data = get_error_test_data(
            dim, device, min_bound, max_bound,
            n_test_points=n_test_points,
            n_biharmonic_points=n_biharmonic_points,
        )

    was_training_u = model_u.training
    was_training_p = model_p.training
    model_u.eval()
    model_p.eval()

    X_main = test_data["main"]

    X_u = X_main.detach().requires_grad_(True)
    u_pred = model_u(X_u)
    with torch.no_grad():
        u_true = u_analytic_true(X_u)
    u_rel_err = _relative_l2(u_pred.detach() - u_true, u_true)

    grad_u_pred = gradient(u_pred, X_u, create_graph=False)
    with torch.no_grad():
        grad_u_true = grad_u_analytic_true(X_u)
    grad_u_rel_err = _relative_l2(grad_u_pred - grad_u_true, grad_u_true)

    X_p = X_main.detach().requires_grad_(True)
    p_pred = model_p(X_p)
    with torch.no_grad():
        lap_u_true = lap_u_analytic_true(X_p)
    lap_u_rel_err = _relative_l2(p_pred.detach() - lap_u_true, lap_u_true)

    grad_p_pred = gradient(p_pred, X_p, create_graph=False)
    with torch.no_grad():
        grad_lap_u_true = grad_lap_u_analytic_true(X_p)
    grad_lap_u_rel_err = _relative_l2(grad_p_pred - grad_lap_u_true, grad_lap_u_true)

    X_biharmonic = test_data["biharmonic"].detach().requires_grad_(True)
    p_pred_biharmonic = model_p(X_biharmonic)
    biharmonic_pred = laplacian(p_pred_biharmonic, X_biharmonic, create_graph=True)
    with torch.no_grad():
        biharmonic_true = biharmonic_u_analytic_true(X_biharmonic)
    bihar_u_rel_err = _relative_l2(biharmonic_pred.detach() - biharmonic_true, biharmonic_true)

    if was_training_u:
        model_u.train()
    if was_training_p:
        model_p.train()

    return {
        "u": u_rel_err,
        "grad_u": grad_u_rel_err,
        "lap_u": lap_u_rel_err,
        "grad_lap_u": grad_lap_u_rel_err,
        "biharmonic": bihar_u_rel_err,
    }


def calculate_relative_l2_error(model_u, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    """u 的相对误差"""
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    model_u.eval()
    with torch.no_grad():
        u_pred = model_u(X_test)
        u_true = u_analytic_true(X_test)
        diff_norm = torch.norm(u_pred - u_true)
        true_norm = torch.norm(u_true)
        relative_error = diff_norm / true_norm
    model_u.train()
    return relative_error.item()


def calculate_grad_u_relative_l2_error(model_u, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    """∇u 的相对误差 (通过 grad(model_u))"""
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    X_test.requires_grad_(True)

    model_u.eval()
    u_pred = model_u(X_test)
    grad_u_pred = gradient(u_pred, X_test, create_graph=False)

    with torch.no_grad():
        grad_u_true = grad_u_analytic_true(X_test)
        diff_norm = torch.norm(grad_u_pred - grad_u_true)
        true_norm = torch.norm(grad_u_true)
        relative_error = diff_norm / true_norm
    model_u.train()
    return relative_error.item()


# --- 新增的三个误差函数 ---

def calculate_lap_u_relative_l2_error(model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    """
    Δu 的相对误差
    使用 model_p 作为 Δu 的近似值
    """
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    model_p.eval()
    with torch.no_grad():
        # 预测值: p (即 Δu)
        lap_u_pred = model_p(X_test)
        # 真值: Δu_true
        lap_u_true = lap_u_analytic_true(X_test)

        diff_norm = torch.norm(lap_u_pred - lap_u_true)
        true_norm = torch.norm(lap_u_true)
        relative_error = diff_norm / true_norm
    model_p.train()
    return relative_error.item()


def calculate_grad_lap_u_relative_l2_error(model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    """
    ∇(Δu) 的相对误差
    计算 ∇(model_p)
    """
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    X_test.requires_grad_(True)

    model_p.eval()
    p_pred = model_p(X_test)
    # 计算 ∇p
    grad_p_pred = gradient(p_pred, X_test, create_graph=False)

    with torch.no_grad():
        # 真值: ∇(Δu)_true
        grad_lap_u_true = grad_lap_u_analytic_true(X_test)

        diff_norm = torch.norm(grad_p_pred - grad_lap_u_true)
        true_norm = torch.norm(grad_lap_u_true)
        relative_error = diff_norm / true_norm
    model_p.train()
    return relative_error.item()


def calculate_biharmonic_u_relative_l2_error(model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=10000):
    """
    Δ^2 u 的相对误差
    计算 Δ(model_p)
    """
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    # 必须设置 requires_grad 为 True，否则无法对输入求导
    X_test.requires_grad_(True)

    model_p.eval()
    p_pred = model_p(X_test)

    # --- 修正点开始 ---
    # 计算 Δp (二阶导数)。
    # 注意: 即使是测试阶段，计算二阶导数也必须设置 create_graph=True，
    # 因为 laplacian 函数内部需要对一阶导数再次求导，这要求一阶导数必须连接在计算图上。
    biharmonic_pred = laplacian(p_pred, X_test, create_graph=True)
    # --- 修正点结束 ---

    with torch.no_grad():
        # 真值: Δ^2 u_true (即源项 f)
        biharmonic_true = biharmonic_u_analytic_true(X_test)

        diff_norm = torch.norm(biharmonic_pred - biharmonic_true)
        true_norm = torch.norm(biharmonic_true)
        relative_error = diff_norm / true_norm

    model_p.train()
    return relative_error.item()



"""
def calculate_relative_l2_error(model_u, dim, device, min_bound=-1,max_bound=1,n_test_points=100000):
    sampler = qmc.LatinHypercube(d=dim, seed=42)
    X_test_np = sampler.random(n=n_test_points)
    X_test_0 = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    X_test = min_bound + X_test_0 * (max_bound-min_bound)

    model_u.eval()

    with torch.no_grad():
        u_pred = model_u(X_test)
        u_true = u_analytic_true(X_test)
        # relative L2 误差 = ||u_pred - u_true||_2 / ||u_true||_2
        diff_norm = torch.norm(u_pred - u_true)
        true_norm = torch.norm(u_true)
        relative_error = diff_norm / true_norm
    model_u.train()

    return relative_error.item()


# --- 新增: 计算 ∇u 的相对误差 ---
def calculate_grad_u_relative_l2_error(model_u, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    
    sampler = qmc.LatinHypercube(d=dim, seed=42)
    X_test_np = sampler.random(n=n_test_points)
    X_test_0 = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    X_test = min_bound + X_test_0 * (max_bound - min_bound) # (N, D)

    # 关键: 我们需要对 X_test 计算梯度
    X_test.requires_grad_(True)

    model_u.eval() # 使用 model_u

    # 1. 获取预测的 u
    u_pred = model_u(X_test) # (N, 1)

    # 2. 计算预测的梯度 ∇u
    # (我们不在 no_grad 上下文中执行此操作)
    # create_graph=False 因为我们不需要为这个误差反向传播
    grad_u_pred = gradient(u_pred, X_test, create_graph=False) # (N, D)

    with torch.no_grad():
        # 3. 获取真实的梯度
        grad_u_true = grad_u_analytic_true(X_test) # (N, D)

        # 4. 计算相对 L2 误差
        diff_norm = torch.norm(grad_u_pred - grad_u_true)
        true_norm = torch.norm(grad_u_true)
        relative_error = diff_norm / true_norm

    model_u.train() # 恢复 model_u 训练模式

    return relative_error.item() 
    """