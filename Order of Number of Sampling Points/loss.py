import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import time
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def u_analytic_true(x):
    """真解 u_true(x) = sum(sin(pi/2 * x_k))"""
    return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)


def grad_u_analytic_true(x):
    """
    真解的梯度 ∇u_true(x)
    u_true(x) = sum(sin(pi/2 * x_k))
    (∇u_true(x))_i = pi/2 * cos(pi/2 * x_i)
    """
    
    return (torch.pi / 2) * torch.cos(torch.pi / 2 * x)

def lap_u_analytic_true(x):
    """
    Δu = - (pi/2)^2 * u
    """
    return -(torch.pi**2 / 4) * u_analytic_true(x)

def grad_lap_u_analytic_true(x):
    """
    ∇(Δu) = - (pi/2)^3 * cos(pi/2 * x)
    """
    return -(torch.pi**3 / 8) * torch.cos(torch.pi / 2 * x)

def biharmonic_u_analytic_true(x):
    """
    Δ^2 u = (pi/2)^4 * u
    """
    return (torch.pi**4 / 16) * u_analytic_true(x)


def gradient(y, x, create_graph=True):
    
    grad_y = torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=create_graph 
    )[0]  
    return grad_y
def laplacian(y, x, create_graph=True):
    
    grad_y = torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=True
    )[0]  
    div = 0.0
    for i in range(x.shape[1]):  
        grad_grad_i = torch.autograd.grad(
            grad_y[:, i:i + 1], x,
            grad_outputs=torch.ones_like(grad_y[:, i:i + 1]),
            create_graph=create_graph,
            retain_graph=True
        )[0]  
        div += grad_grad_i[:, i:i + 1]  

    return div


def compute_adaptive_weight(loss_pde, loss_bc, parameters):
    
    
    params_list = list(parameters)
    grad_pde = torch.autograd.grad(loss_pde, params_list, retain_graph=True, allow_unused=True)
    grad_bc = torch.autograd.grad(loss_bc, params_list, retain_graph=True, allow_unused=True)

    
    grad_pde_valid = [g for g in grad_pde if g is not None]
    grad_bc_valid = [g for g in grad_bc if g is not None]

    if not grad_pde_valid or not grad_bc_valid:
        return 1.0

    
    max_grad_pde = torch.max(torch.stack([torch.max(torch.abs(g)) for g in grad_pde_valid]))
    max_grad_bc = torch.max(torch.stack([torch.max(torch.abs(g)) for g in grad_bc_valid]))

    
    if max_grad_bc == 0:
        return 1.0

    return (max_grad_pde / max_grad_bc).item()



def calculate_loss(model_u, model_p, data, lambda_bc=100.0):  # 修改: 接收 lambda_bc

    
    X_colloc = data.X_colloc.clone().requires_grad_(True)
    f_true = data.f_values

    X_boundary = data.X_boundary.clone().requires_grad_(True)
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
    grad_u_boundary = torch.autograd.grad(
        u_pred_boundary, X_boundary,
        grad_outputs=torch.ones_like(u_pred_boundary),
        create_graph=True,
        retain_graph=True
    )[0]
    dn_u_pred = torch.sum(grad_u_boundary * N_boundary, dim=1, keepdim=True)

    # loss 4: ||∂n(u) - h||^2
    loss_bc_dn = F.mse_loss(dn_u_pred, h_true)

    
    loss_pde = loss_pde1 + loss_pde2
    loss_bc = loss_bc_u + loss_bc_dn
    total_loss = loss_pde + lambda_bc * loss_bc

    return {
        "total_loss": total_loss,
        "loss_pde": loss_pde,  
        "loss_bc": loss_bc,  
        "loss_pde1_lap_p": loss_pde1,
        "loss_pde2_p_lap_u": loss_pde2,
        "loss_bc_u": loss_bc_u,
        "loss_bc_dn": loss_bc_dn
    }





def _get_test_data(dim, device, min_bound, max_bound, n_test_points):
    rng = np.random.default_rng(42)
    X_test_np = rng.uniform(min_bound, max_bound, size=(n_test_points, dim))
    X_test = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    return X_test


def calculate_relative_l2_error(model_u, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    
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



def calculate_lap_u_relative_l2_error(model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    model_p.eval()
    with torch.no_grad():
        
        lap_u_pred = model_p(X_test)
        
        lap_u_true = lap_u_analytic_true(X_test)

        diff_norm = torch.norm(lap_u_pred - lap_u_true)
        true_norm = torch.norm(lap_u_true)
        relative_error = diff_norm / true_norm
    model_p.train()
    return relative_error.item()


def calculate_grad_lap_u_relative_l2_error(model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=100000):
    
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)
    X_test.requires_grad_(True)

    model_p.eval()
    p_pred = model_p(X_test)
    
    grad_p_pred = gradient(p_pred, X_test, create_graph=False)

    with torch.no_grad():
        
        grad_lap_u_true = grad_lap_u_analytic_true(X_test)

        diff_norm = torch.norm(grad_p_pred - grad_lap_u_true)
        true_norm = torch.norm(grad_lap_u_true)
        relative_error = diff_norm / true_norm
    model_p.train()
    return relative_error.item()


def calculate_biharmonic_u_relative_l2_error(model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=10000):
    
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    
    X_test.requires_grad_(True)

    model_p.eval()
    p_pred = model_p(X_test)

    
    biharmonic_pred = laplacian(p_pred, X_test, create_graph=True)
    

    with torch.no_grad():
       
        biharmonic_true = biharmonic_u_analytic_true(X_test)

        diff_norm = torch.norm(biharmonic_pred - biharmonic_true)
        true_norm = torch.norm(biharmonic_true)
        relative_error = diff_norm / true_norm

    model_p.train()
    return relative_error.item()


def calculate_combined_evaluation_error(model_u, model_p, dim, device, min_bound=-1, max_bound=1, n_test_points=10000):
    

    
    rng = np.random.default_rng(42)
    X_test_np = rng.uniform(min_bound, max_bound, size=(n_test_points, dim))
    X_test = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    X_test.requires_grad_(True)  

    model_u.eval()
    model_p.eval()

    
    phi0 = model_u(X_test)
    grad_phi0 = torch.autograd.grad(phi0, X_test, grad_outputs=torch.ones_like(phi0), create_graph=True)[0]

    lap_phi0 = torch.zeros_like(phi0)
    for i in range(dim):
        grad_phi0_i = grad_phi0[:, i:i + 1]
        lap_phi0 += \
        torch.autograd.grad(grad_phi0_i, X_test, grad_outputs=torch.ones_like(grad_phi0_i), create_graph=True)[0][
            :, i:i + 1]

    
    phi1 = model_p(X_test)
    grad_phi1 = torch.autograd.grad(phi1, X_test, grad_outputs=torch.ones_like(phi1), create_graph=True)[0]

    lap_phi1 = torch.zeros_like(phi1)
    for i in range(dim):
        grad_phi1_i = grad_phi1[:, i:i + 1]
        lap_phi1 += \
        torch.autograd.grad(grad_phi1_i, X_test, grad_outputs=torch.ones_like(grad_phi1_i), create_graph=True)[0][
            :, i:i + 1]

    
    with torch.no_grad():
        u_star = u_analytic_true(X_test)
        grad_u_star = grad_u_analytic_true(X_test)
        lap_u_star = lap_u_analytic_true(X_test)
        bihar_u_star = biharmonic_u_analytic_true(X_test)

    
    err_h1 = torch.mean((phi0 - u_star) ** 2) + torch.mean(
        torch.sum((grad_phi0 - grad_u_star) ** 2, dim=1, keepdim=True))

    
    err_lap0 = torch.mean((lap_phi0 - lap_u_star) ** 2)

    
    err_lap1 = torch.mean((lap_phi1 - bihar_u_star) ** 2)

    
    err_phi1_consist = torch.mean((phi1 - lap_u_star) ** 2)

    total_combined_error = err_h1 + err_lap0 + err_lap1 + err_phi1_consist

    return total_combined_error.item(), {
        "H1_Error_Sq": err_h1.item(),
        "Lap_Phi0_Error_Sq": err_lap0.item(),
        "Lap_Phi1_Error_Sq": err_lap1.item(),
        "Phi1_Consistency_Sq": err_phi1_consist.item()
    }

