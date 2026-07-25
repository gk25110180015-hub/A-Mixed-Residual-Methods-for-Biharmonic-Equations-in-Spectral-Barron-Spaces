import os
import matplotlib.pyplot as plt
import torch
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False  
import random
random.seed(42)  
np.random.seed(42)


torch.manual_seed(42)


if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)  


torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def compute_mu(model, n_grid=64, n_iter=5, device='cpu'):
   
    print(f"Starting Power Iteration for mu calculation (n_iter={n_iter})...")

    
    model.eval()

    
    psi = torch.randn(1, 1, n_grid, n_grid, device=device)

    
    for i in range(n_iter):
        
        psi = psi.detach().requires_grad_(True)

        
        output = model(psi)

       
        loss = 0.5 * torch.sum(output ** 2)

        
        g = torch.autograd.grad(loss, psi, create_graph=False)[0]

        
        g_norm = torch.norm(g)

        
        if g_norm < 1e-20:
            print(f"Warning: Gradient norm is near zero at iteration {i}. Stopping.")
            break

        
        psi = g / g_norm

        if (i + 1) % 1 == 0:
            print(f"  Iteration {i + 1}/{n_iter}, Norm: {g_norm:.4e}")

   
    print("Loop finished. Calculating final mu...")

    
    psi_final = psi.detach().requires_grad_(True)

    
    output_final = model(psi_final)
    loss_final = 0.5 * torch.sum(output_final ** 2)
    g_final = torch.autograd.grad(loss_final, psi_final, create_graph=False)[0]

    
    norm_final = torch.norm(g_final)

    if norm_final < 1e-20:
        print("Error: Final norm is zero, mu is undefined.")
        return float('inf')

   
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


def plot3Dsurf(X,Y,Z,save_path=None,tilte=''):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis')

    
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
    

    temp = np.sin((np.pi / 2) * X)

    
    res = np.sum(temp, axis=-1, keepdims=True)

    return res


def plot_slice(model_phi_0, dim, result_dir, config_name, device, n_grid=100, fixed_val=0.5):
    
    model_phi_0.eval()

    x1_vals = np.linspace(-1.0, 1.0, n_grid)
    x2_vals = np.linspace(-1.0, 1.0, n_grid)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)  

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