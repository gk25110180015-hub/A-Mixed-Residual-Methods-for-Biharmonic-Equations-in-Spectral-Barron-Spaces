import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time
from torch.func import functional_call, vmap, grad, jacrev

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
from scipy.stats import qmc

def u_analytic_true(x):
    """真解 u_true(x) = sum(sin(pi/2 * x_k))"""
    return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

def grad_u_analytic_true(x):
    
    return (torch.pi / 2) * torch.cos(torch.pi / 2 * x)

def lap_u_analytic_true(x):
    """Δu = - (pi/2)^2 * u"""
    return -(torch.pi**2 / 4) * u_analytic_true(x)

def grad_lap_u_analytic_true(x):
    """∇(Δu) = - (pi/2)^3 * cos(pi/2 * x)"""
    return -(torch.pi**3 / 8) * torch.cos(torch.pi / 2 * x)

def biharmonic_u_analytic_true(x):
    """Δ^2 u = (pi/2)^4 * u"""
    return (torch.pi**4 / 16) * u_analytic_true(x)


def get_model_predictions_vmap(model, x):
   
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

   
    def compute_per_point(params, buffers, x_single):
        
        def u_fn(x_in):
            return functional_call(model, (params, buffers), x_in.unsqueeze(0)).squeeze()

        
        u_val = u_fn(x_single)
        grad_val = jacrev(u_fn)(x_single)

        
        def lap_fn(x_in):
            hessian = jacrev(jacrev(u_fn))(x_in)
            return torch.trace(hessian)

        lap_val = lap_fn(x_single)

        
        hessian_lap = jacrev(jacrev(lap_fn))(x_single)
        biharmonic_val = torch.trace(hessian_lap)

        
        grad_lap_val = jacrev(lap_fn)(x_single)

        return u_val, grad_val, lap_val, grad_lap_val, biharmonic_val

    
    batch_compute = vmap(compute_per_point, in_dims=(None, None, 0))

    
    return batch_compute(params, buffers, x)


def calculate_loss(model, data, lambda_bc=100.0):
    
    
    X_colloc = data.X_colloc
    f_true = data.f_values

    X_boundary = data.X_boundary
    N_boundary = data.N_boundary
    g_true = data.g_u_values
    h_true = data.g_dn_values

    
    _, _, _, _, biharmonic_pred = get_model_predictions_vmap(model, X_colloc)

    
    loss_pde = F.mse_loss(biharmonic_pred.unsqueeze(1), f_true)

    
    u_bc_pred = model(X_boundary)
    loss_bc_u = F.mse_loss(u_bc_pred, g_true)

    

    
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def compute_grad_only(p, b, x):
        def u_fn(xin): return functional_call(model, (p, b), xin.unsqueeze(0)).squeeze()

        return jacrev(u_fn)(x)

    grad_vmap = vmap(compute_grad_only, in_dims=(None, None, 0))
    grads_boundary = grad_vmap(params, buffers, X_boundary)

    
    dn_pred = torch.sum(grads_boundary * N_boundary, dim=1, keepdim=True)
    loss_bc_dn = F.mse_loss(dn_pred, h_true)

    
    lambda_pde = 1.0

    total_loss = lambda_pde * loss_pde + lambda_bc * (loss_bc_u + loss_bc_dn)

    return {
        "total_loss": total_loss,
        "loss_pde": loss_pde,
        "loss_bc_u": loss_bc_u,
        "loss_bc_dn": loss_bc_dn
    }




def _get_test_data(dim, device, min_bound, max_bound, n_test_points):
    sampler = qmc.Sobol(d=dim, scramble=True, seed=42)
    X_test_np = sampler.random(n=n_test_points)
    X_test_0 = torch.tensor(X_test_np, dtype=torch.float64, device=device)
    X_test = min_bound + X_test_0 * (max_bound - min_bound)
    return X_test


def calculate_all_errors(model, dim, device, min_bound=-1, max_bound=1, n_test_points=5000):
   
    X_test = _get_test_data(dim, device, min_bound, max_bound, n_test_points)

    
    model.eval()

    with torch.no_grad():  
        
        u_pred, grad_u_pred, lap_u_pred, grad_lap_u_pred, bihar_u_pred = get_model_predictions_vmap(model, X_test)

       
        u_true = u_analytic_true(X_test).squeeze()
        grad_u_true = grad_u_analytic_true(X_test)
        lap_u_true = lap_u_analytic_true(X_test).squeeze()
        grad_lap_u_true = grad_lap_u_analytic_true(X_test)
        bihar_true = biharmonic_u_analytic_true(X_test).squeeze()

        
        def rel_err(pred, true):
            return (torch.norm(pred - true) / torch.norm(true)).item()

        err_u = rel_err(u_pred, u_true)
        err_grad_u = rel_err(grad_u_pred, grad_u_true)
        err_lap_u = rel_err(lap_u_pred, lap_u_true)
        err_grad_lap_u = rel_err(grad_lap_u_pred, grad_lap_u_true)
        err_bihar_u = rel_err(bihar_u_pred, bihar_true)

    model.train()
    return err_u, err_grad_u, err_lap_u, err_grad_lap_u, err_bihar_u