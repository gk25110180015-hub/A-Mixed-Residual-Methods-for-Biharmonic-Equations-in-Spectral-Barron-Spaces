import os

# 防止 OpenMP 多次初始化冲突 (libiomp5md.dll问题)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from scipy.stats import qmc

torch.manual_seed(42)

# 如果使用 GPU，还要设置 GPU 随机数
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)  # 如果有多个 GPU


class BiharmonicPINNDataGenerator:
    """
    为 [0,1]^D 域上的双调和方程 (Delta^2 u = f) 生成 PINN 训练数据。

    该类会生成:
    1. 内部点 (X_colloc) 及其对应的源项值 (f_values)
    2. 边界点 (X_boundary) 及其对应的法向量 (N_boundary)
    3. 边界条件 g_1 (Dirichlet, g_u_values) 和 g_2 (Neumann, g_dn_values)
    """

    def __init__(self, n_collocation, n_boundary, dim=5, domain_bounds=(-1.0, 1.0),
                 device=None, dtype=None):
        """
        初始化数据生成器。

        参数:
        - n_collocation (int): 内部采样点 (PDE 点) 的数量
        - n_boundary (int): 边界采样点 (BC 点) 的总数量
        - dim (int): 问题的维度 (默认为 5)
        - device (torch.device, optional): 用于存储 tensor 的设备
        """
        self.n_collocation = n_collocation
        self.n_boundary = n_boundary
        self.dim = dim
        self.min_bound = domain_bounds[0]
        self.max_bound = domain_bounds[1]
        self.domain_width = self.max_bound - self.min_bound

        # 1. 设置设备
        if device:
            self.device = device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if dtype is not None else torch.get_default_dtype()

        # 2. 初始化用于存储数据的属性
        self.X_colloc = None
        self.f_values = None
        self.X_boundary = None
        self.N_boundary = None
        self.g_u_values = None
        self.g_dn_values = None
        self.n_boundary_actual = 0  # 实际生成的边界点数

        self.generate_data()

    # --- 静态方法: 问题定义 (Analytical Functions) ---
    # 这些函数定义了我们求解的特定问题。
    @staticmethod
    def u_analytic(x):
        """解析解 u(x) = sum(sin(pi/2 * x_k))"""
        return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

    @staticmethod
    def f_source(x):
        """f = (pi^4 / 16) * sum(sin(pi/2 * x_k))"""
        return (torch.pi ** 4 / 16) * torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

    @staticmethod
    def g1_boundary_u(x):
        """g = sum(sin(pi/2 * x_k))"""
        return torch.sum(torch.sin(torch.pi / 2 * x), dim=1, keepdim=True)

    @staticmethod
    def g2_boundary_dn(x, n):
        """h = 0"""
        # 返回一个形状为 (N, 1) 的零张量
        return torch.zeros_like(x[:, :1])

    # --- 内部方法: 数据生成 ---

    def _generate_collocation_data(self):
        """在 [0,1]^D 生成并缩放"""
        sampler = qmc.Sobol(d=self.dim, scramble=True, seed=42)
        samples_0 = sampler.random(n=self.n_collocation)
        samples = self.min_bound + samples_0 * self.domain_width

        self.X_colloc = torch.tensor(samples, dtype=self.dtype, device=self.device)

        self.f_values = self.f_source(self.X_colloc)

    def _generate_boundary_data(self):
        # D 维超立方体有 2*D 个面
        n_per_face = self.n_boundary // (2 * self.dim)
        self.n_boundary_actual = n_per_face * (2 * self.dim)

        sampler = qmc.Sobol(d=self.dim - 1, scramble=True, seed=42)

        all_X_b = []
        all_n_b = []

        for i in range(self.dim):
            # 1. 生成 (D-1) 维的点
            points_on_face_0 = torch.tensor(sampler.random(n=n_per_face),
                                            dtype=self.dtype, device=self.device)
            points_on_face = self.min_bound + points_on_face_0 * self.domain_width

            # --- 面: x_i = 0 ---
            X_b_neg = torch.full((n_per_face, self.dim), self.min_bound,
                                 dtype=self.dtype, device=self.device)
            n_b_neg = torch.zeros(n_per_face, self.dim, dtype=self.dtype, device=self.device)

            X_b_neg[:, :i] = points_on_face[:, :i]
            X_b_neg[:, i + 1:] = points_on_face[:, i:]
            n_b_neg[:, i] = -1.0

            # --- 面: x_i = 1 ---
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
        """调用所有数据生成方法。"""
        self._generate_collocation_data()
        self._generate_boundary_data()

    def to(self, device=None, dtype=None):
        """Move all training tensors and recompute targets at the requested precision."""
        target_device = torch.device(device) if device is not None else self.device
        target_dtype = dtype if dtype is not None else self.dtype

        self.X_colloc = self.X_colloc.to(device=target_device, dtype=target_dtype)
        self.X_boundary = self.X_boundary.to(device=target_device, dtype=target_dtype)
        self.N_boundary = self.N_boundary.to(device=target_device, dtype=target_dtype)

        # Recompute analytical values after conversion instead of merely widening
        # already-rounded FP32 targets to FP64 before L-BFGS.
        self.f_values = self.f_source(self.X_colloc)
        self.g_u_values = self.g1_boundary_u(self.X_boundary)
        self.g_dn_values = self.g2_boundary_dn(self.X_boundary, self.N_boundary)

        self.device = target_device
        self.dtype = target_dtype
        return self

    def print_summary(self):
        """打印所有生成数据的形状和示例。"""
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


"""
if __name__ == "__main__":
    # 1. 设置参数
    N_COLLOCATION = 20000
    N_BOUNDARY = 5000

    # 2. 创建类的实例
    # 实例化的过程会自动调用 generate_data()
    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=5
    )

    # 3. 打印数据概览
    data_generator.print_summary()

    # 4. 在训练中访问数据
    # 你现在可以从实例中直接获取所有数据
    X_train_pde = data_generator.X_colloc
    f_train_pde = data_generator.f_values

    X_train_bc = data_generator.X_boundary
    N_train_bc = data_generator.N_boundary
    g_train_u = data_generator.g_u_values
    g_train_dn = data_generator.g_dn_values

    print("\n--- 数据访问示例 ---")
    print(f"X_train_pde shape: {X_train_pde.shape}")
    print(f"X_train_bc shape: {X_train_bc.shape}")

    """

