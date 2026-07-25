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


def explicit_gradient(model, x):
    """显式计算单隐藏层 ReLU5/5! 标量网络的输出及其空间梯度。"""
    return model.forward_with_explicit_gradient(x)


def explicit_divergence(model, x):
    """显式计算单隐藏层 ReLU5/5! 向量网络的输出及其散度。"""
    return model.forward_with_explicit_divergence(x)



def calculate_loss_components(
    model_phi_0, model_psi_0, model_phi_1, model_psi_1,
    X_colloc, f_true, X_boundary, N_boundary, g_true, h_true,
):
    """Pure tensor loss graph used by eager mode and torch.compile/AOTAutograd."""
    phi_0_pred, grad_phi_0 = explicit_gradient(model_phi_0, X_colloc)
    psi_0_pred, div_psi_0 = explicit_divergence(model_psi_0, X_colloc)
    phi_1_pred, grad_phi_1 = explicit_gradient(model_phi_1, X_colloc)
    psi_1_pred, div_psi_1 = explicit_divergence(model_psi_1, X_colloc)

    loss_pde1 = F.mse_loss(div_psi_1, f_true)
    loss_comp1 = F.mse_loss(psi_1_pred, grad_phi_1)
    loss_pde2 = F.mse_loss(phi_1_pred, div_psi_0)
    loss_comp2 = F.mse_loss(psi_0_pred, grad_phi_0)

    phi_0_pred_boundary = model_phi_0(X_boundary)
    loss_bc_u = F.mse_loss(phi_0_pred_boundary, g_true)
    psi_0_pred_boundary = model_psi_0(X_boundary)
    dn_phi_0_pred = torch.sum(
        psi_0_pred_boundary * N_boundary, dim=1, keepdim=True
    )
    loss_bc_dn = F.mse_loss(dn_phi_0_pred, h_true)
    return loss_pde1, loss_comp1, loss_pde2, loss_comp2, loss_bc_u, loss_bc_dn


def calculate_loss(model_phi_0, model_psi_0, model_phi_1, model_psi_1, data,
                   lambda_bc1=1000.0, lambda_bc2=1000.0,
                   lambda_1=200, lambda_2=100, lambda_3=100, lambda_4=1,
                   lambda_bc=None):
    """Calculate the six-term MIM objective."""
    if lambda_bc is not None:
        lambda_bc1 = lambda_bc2 = lambda_bc

    components = calculate_loss_components(
        model_phi_0, model_psi_0, model_phi_1, model_psi_1,
        data.X_colloc, data.f_values,
        data.X_boundary, data.N_boundary, data.g_u_values, data.g_dn_values,
    )
    loss_pde1, loss_comp1, loss_pde2, loss_comp2, loss_bc_u, loss_bc_dn = components
    total_loss = (
        lambda_1 * loss_pde1
        + lambda_2 * loss_comp1
        + lambda_3 * loss_pde2
        + lambda_4 * loss_comp2
        + lambda_bc1 * loss_bc_u
        + lambda_bc2 * loss_bc_dn
    )

    return {
        "total_loss": total_loss,
        "loss_pde1_div_psi1": loss_pde1,
        "loss_comp1_psi1_grad_phi1": loss_comp1,
        "loss_pde2_phi1_div_psi0": loss_pde2,
        "loss_comp2_psi0_grad_phi0": loss_comp2,
        "loss_bc_u": loss_bc_u,
        "loss_bc_dn": loss_bc_dn
    }


_TEST_DATA_CACHE = {}


def _get_test_data(dim, device, dtype, min_bound, max_bound, n_test_points):
    sampler = qmc.Sobol(d=dim, scramble=True, seed=42)
    X_test_np = sampler.random(n=n_test_points)
    X_test_0 = torch.tensor(X_test_np, dtype=dtype, device=device)
    X_test = min_bound + X_test_0 * (max_bound - min_bound)
    return X_test


def _get_cached_test_data_and_true_solutions(
    dim, device, dtype, min_bound, max_bound, n_test_points,
):
    device_key = (device.type, device.index)
    key = (dim, device_key, dtype, min_bound, max_bound, n_test_points)
    if key not in _TEST_DATA_CACHE:
        X_test = _get_test_data(
            dim, device, dtype, min_bound, max_bound, n_test_points
        )
        with torch.no_grad():
            _TEST_DATA_CACHE[key] = (
                X_test,
                u_analytic_true(X_test),
                grad_u_analytic_true(X_test),
                lap_u_analytic_true(X_test),
                grad_lap_u_analytic_true(X_test),
                biharmonic_u_analytic_true(X_test),
            )
    return _TEST_DATA_CACHE[key]


def clear_test_data_cache():
    """Release cached evaluation tensors, e.g. at the FP32-to-FP64 transition."""
    _TEST_DATA_CACHE.clear()


def calculate_relative_l2_error(model_phi_0, dim, device, min_bound=-1, max_bound=1, n_test_points=2500):
    """u 的相对误差 (使用 phi_0)"""
    dtype = next(model_phi_0.parameters()).dtype
    X_test = _get_test_data(dim, device, dtype, min_bound, max_bound, n_test_points)
    model_phi_0.eval()
    with torch.no_grad():
        u_pred = model_phi_0(X_test)
        u_true = u_analytic_true(X_test)
        diff_norm = torch.norm(u_pred - u_true)
        true_norm = torch.norm(u_true)
        relative_error = diff_norm / true_norm
    model_phi_0.train()
    return relative_error.item()


def calculate_grad_u_relative_l2_error(model_psi_0, dim, device, min_bound=-1, max_bound=1, n_test_points=2500):
    """∇u 的相对误差 (使用 psi_0)"""
    dtype = next(model_psi_0.parameters()).dtype
    X_test = _get_test_data(dim, device, dtype, min_bound, max_bound, n_test_points)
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

def calculate_lap_u_relative_l2_error(model_phi_1, dim, device, min_bound=-1, max_bound=1, n_test_points=2500):
    """
    Δu 的相对误差
    在 MIM 中，phi_1 直接近似 Δu
    """
    dtype = next(model_phi_1.parameters()).dtype
    X_test = _get_test_data(dim, device, dtype, min_bound, max_bound, n_test_points)
    model_phi_1.eval()
    with torch.no_grad():
        lap_u_pred = model_phi_1(X_test)  # 直接预测
        lap_u_true = lap_u_analytic_true(X_test)

        diff_norm = torch.norm(lap_u_pred - lap_u_true)
        true_norm = torch.norm(lap_u_true)
        relative_error = diff_norm / true_norm
    model_phi_1.train()
    return relative_error.item()


def calculate_grad_lap_u_relative_l2_error(model_psi_1, dim, device, min_bound=-1, max_bound=1, n_test_points=2500):
    """
    ∇(Δu) 的相对误差
    在 MIM 中，psi_1 直接近似 ∇(Δu)
    """
    dtype = next(model_psi_1.parameters()).dtype
    X_test = _get_test_data(dim, device, dtype, min_bound, max_bound, n_test_points)
    model_psi_1.eval()
    with torch.no_grad():
        grad_lap_u_pred = model_psi_1(X_test)  # 直接预测
        grad_lap_u_true = grad_lap_u_analytic_true(X_test)

        diff_norm = torch.norm(grad_lap_u_pred - grad_lap_u_true)
        true_norm = torch.norm(grad_lap_u_true)
        relative_error = diff_norm / true_norm
    model_psi_1.train()
    return relative_error.item()


def calculate_biharmonic_u_relative_l2_error(model_psi_1, dim, device, min_bound=-1, max_bound=1, n_test_points=2500):
    """
    Δ^2 u 的相对误差
    在 MIM 中，Δ^2 u = div(psi_1)
    """
    dtype = next(model_psi_1.parameters()).dtype
    X_test = _get_test_data(dim, device, dtype, min_bound, max_bound, n_test_points)

    model_psi_1.eval()

    with torch.no_grad():
        # 直接从单隐藏层权重显式计算 div(psi_1)。
        _, biharmonic_pred = explicit_divergence(model_psi_1, X_test)
        biharmonic_true = biharmonic_u_analytic_true(X_test)

        diff_norm = torch.norm(biharmonic_pred - biharmonic_true)
        true_norm = torch.norm(biharmonic_true)
        relative_error = diff_norm / true_norm

    model_psi_1.train()
    return relative_error.item()


def calculate_all_relative_l2_errors(
    model_phi_0, model_psi_0, model_phi_1, model_psi_1, dim, device,
    min_bound=-1, max_bound=1, n_test_points=2500, n_derivative_test_points=2500,
):
    """一次生成测试点，计算训练日志需要的全部相对 L2 误差。"""
    dtype = next(model_phi_0.parameters()).dtype
    X_test, u_true, grad_u_true, _, _, _ = (
        _get_cached_test_data_and_true_solutions(
            dim, device, dtype, min_bound, max_bound, n_test_points
        )
    )
    X_derivative_test, _, _, lap_u_true, grad_lap_u_true, biharmonic_true = (
        _get_cached_test_data_and_true_solutions(
            dim, device, dtype, min_bound, max_bound, n_derivative_test_points
        )
    )

    models = (model_phi_0, model_psi_0, model_phi_1, model_psi_1)
    training_states = [model.training for model in models]
    for model in models:
        model.eval()

    with torch.no_grad():
        u_pred = model_phi_0(X_test)
        u_error = (torch.norm(u_pred - u_true) / torch.norm(u_true)).item()

        grad_u_pred = model_psi_0(X_test)
        grad_u_error = (
            torch.norm(grad_u_pred - grad_u_true) / torch.norm(grad_u_true)
        ).item()

        lap_u_pred = model_phi_1(X_derivative_test)
        lap_u_error = (
            torch.norm(lap_u_pred - lap_u_true) / torch.norm(lap_u_true)
        ).item()

        grad_lap_u_pred = model_psi_1(X_derivative_test)
        grad_lap_u_error = (
            torch.norm(grad_lap_u_pred - grad_lap_u_true) / torch.norm(grad_lap_u_true)
        ).item()

    with torch.no_grad():
        _, biharmonic_pred = explicit_divergence(model_psi_1, X_derivative_test)
        biharmonic_error = (
            torch.norm(biharmonic_pred - biharmonic_true) / torch.norm(biharmonic_true)
        ).item()

    for model, was_training in zip(models, training_states):
        model.train(was_training)

    return u_error, grad_u_error, lap_u_error, grad_lap_u_error, biharmonic_error
