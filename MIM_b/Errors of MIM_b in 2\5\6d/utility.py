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


def plot3Dsurf(X,Y,Z,save_path=None,tilte='3D图'):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis')

    
    fig.colorbar(surf)
    ax.set_xlabel('x-axis')
    ax.set_ylabel('y-axis')
    ax.set_zlabel('z-axis')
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