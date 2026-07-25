import os


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from scipy.stats import qmc

torch.manual_seed(42)


if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)  


class BiharmonicPINNDataGenerator:
    

    def __init__(self, n_collocation, n_boundary, dim=5, domain_bounds=(-1.0, 1.0),
                 device=None, dtype=None):
        
        self.n_collocation = n_collocation
        self.n_boundary = n_boundary
        self.dim = dim
        self.min_bound = domain_bounds[0]
        self.max_bound = domain_bounds[1]
        self.domain_width = self.max_bound - self.min_bound

        
        if device:
            self.device = device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if dtype is not None else torch.get_default_dtype()

       
        self.X_colloc = None
        self.f_values = None
        self.X_boundary = None
        self.N_boundary = None
        self.g_u_values = None
        self.g_dn_values = None
        self.n_boundary_actual = 0  

        self.generate_data()

    
    @staticmethod
    def u_analytic(x):
        
        return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

    @staticmethod
    def f_source(x):
        
        return (torch.pi ** 4 / 16) * torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

    @staticmethod
    def g1_boundary_u(x):
        
        return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

    @staticmethod
    def g2_boundary_dn(x, n):
        
        return torch.zeros_like(x[:, :1])

   

    def _generate_collocation_data(self):
        
        sampler = qmc.Sobol(d=self.dim, scramble=True, seed=42)
        samples_0 = sampler.random(n=self.n_collocation)
        samples = self.min_bound + samples_0 * self.domain_width

        self.X_colloc = torch.tensor(samples, dtype=self.dtype, device=self.device)

        self.f_values = self.f_source(self.X_colloc)

    def _generate_boundary_data(self):
        
        n_per_face = self.n_boundary // (2 * self.dim)
        self.n_boundary_actual = n_per_face * (2 * self.dim)

        sampler = qmc.Sobol(d=self.dim - 1, scramble=True, seed=42)

        all_X_b = []
        all_n_b = []

        for i in range(self.dim):
            
            points_on_face_0 = torch.tensor(sampler.random(n=n_per_face),
                                            dtype=self.dtype, device=self.device)
            points_on_face = self.min_bound + points_on_face_0 * self.domain_width

           
            X_b_neg = torch.full((n_per_face, self.dim), self.min_bound,
                                 dtype=self.dtype, device=self.device)
            n_b_neg = torch.zeros(n_per_face, self.dim, dtype=self.dtype, device=self.device)

            X_b_neg[:, :i] = points_on_face[:, :i]
            X_b_neg[:, i + 1:] = points_on_face[:, i:]
            n_b_neg[:, i] = -1.0

           
            X_b_pos = torch.full((n_per_face, self.dim), self.max_bound,
                                 dtype=self.dtype, device=self.device)
            n_b_pos = torch.zeros(n_per_face, self.dim, dtype=self.dtype, device=self.device)

            X_b_pos[:, :i] = points_on_face[:, :i]
            X_b_pos[:, i + 1:] = points_on_face[:, i:]
            n_b_pos[:, i] = 1.0

            all_X_b.extend([X_b_neg, X_b_pos])
            all_n_b.extend([n_b_neg, n_b_pos])

        self.X_boundary = torch.cat(all_X_b, dim=0)
        self.N_boundary = torch.cat(all_n_b, dim=0)

        self.g_u_values = self.g1_boundary_u(self.X_boundary)
        self.g_dn_values = self.g2_boundary_dn(self.X_boundary, self.N_boundary)

    def generate_data(self):
        
        self._generate_collocation_data()
        self._generate_boundary_data()

    def to(self, device=None, dtype=None):
        
        target_device = torch.device(device) if device is not None else self.device
        target_dtype = dtype if dtype is not None else self.dtype

        self.X_colloc = self.X_colloc.to(device=target_device, dtype=target_dtype)
        self.X_boundary = self.X_boundary.to(device=target_device, dtype=target_dtype)
        self.N_boundary = self.N_boundary.to(device=target_device, dtype=target_dtype)

        
        self.f_values = self.f_source(self.X_colloc)
        self.g_u_values = self.g1_boundary_u(self.X_boundary)
        self.g_dn_values = self.g2_boundary_dn(self.X_boundary, self.N_boundary)

        self.device = target_device
        self.dtype = target_dtype
        return self

    def print_summary(self):
        
        if self.X_colloc is None:
            print("数据尚未生成。")
            return

        print("\n--- 采样结果概览 ---")
        print(f"内部点 X_colloc:")
        print(f"  - 形状: {self.X_colloc.shape}")
        print(f"  - 示例 (前2行):\n{self.X_colloc[:2]}")

        print(f"\n源项值 f(x):")
        print(f"  - 形状: {self.f_values.shape}")
        print(f"  - 示例 (前2行):\n{self.f_values[:2]}")

        print(f"\n边界点 X_boundary:")
        print(f"  - 形状: {self.X_boundary.shape}")
        print(f"  - 示例 (前2行):\n{self.X_boundary[:2]}")

        print(f"\n边界法向量 N_boundary:")
        print(f"  - 形状: {self.N_boundary.shape}")
        print(f"  - 示例 (前2行):\n{self.N_boundary[:2]}")

        print(f"\n边界值 g_1 (u 的值):")
        print(f"  - 形状: {self.g_u_values.shape}")
        print(f"  - 示例 (前2行):\n{self.g_u_values[:2]}")

        print(f"\n边界值 g_2 (法向导数 d(u)/dn 的值):")
        print(f"  - 形状: {self.g_dn_values.shape}")
        print(f"  - 示例 (前2行):\n{self.g_dn_values[:2]}")




