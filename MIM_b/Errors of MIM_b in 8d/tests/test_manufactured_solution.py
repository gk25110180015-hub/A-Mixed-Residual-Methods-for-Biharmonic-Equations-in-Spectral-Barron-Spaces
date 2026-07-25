import torch

from geometry import ManufacturedBiharmonicProblem
from metrics import evaluate_metrics
from mim_residuals import (
    biharmonic_from_dt,
    compute_mixed_residuals,
    gradient_laplacian_from_t,
    laplacian_from_h,
    symmetric_fourth_compressed,
)
from sampling import sample_balanced_boundary
from symmetric_indices import SymmetricIndices


def exact_dt(problem, indices, x):
    dt = x.new_zeros((x.shape[0], indices.n_triples, indices.dim))
    diagonal = problem.frequency**4 * torch.sin(problem.frequency * x)
    for coordinate in range(indices.dim):
        triple = (coordinate, coordinate, coordinate)
        dt[:, indices.triple_to_index[triple], coordinate] = diagonal[:, coordinate]
    return dt


class _ExactUNetwork:
    def __init__(self, problem):
        self.problem = problem

    def __call__(self, x):
        return self.problem.exact_u(x)

    def forward_with_jacobian(self, x):
        return self(x), self.problem.exact_gradient(x)[:, None, :]


class _ExactPNetwork:
    def __init__(self, problem, indices):
        self.problem, self.indices = problem, indices

    def __call__(self, x):
        return self.problem.exact_gradient(x)

    def forward_with_jacobian(self, x):
        h = self.problem.exact_hessian_compressed(x)
        return self(x), h[:, self.indices.pair_matrix(x.device)]


class _ExactHNetwork:
    def __init__(self, problem, indices):
        self.problem, self.indices = problem, indices

    def __call__(self, x):
        return self.problem.exact_hessian_compressed(x)

    def forward_with_jacobian(self, x):
        t = self.problem.exact_third_compressed(x)
        return self(x), t[:, self.indices.triple_from_pair_matrix(x.device)]


class _ExactTNetwork:
    def __init__(self, problem, indices):
        self.problem, self.indices = problem, indices

    def __call__(self, x):
        return self.problem.exact_third_compressed(x)

    def forward_with_jacobian(self, x):
        return self(x), exact_dt(self.problem, self.indices, x)


class _ExactMIMbModel:
    def __init__(self, problem, indices):
        self.u_net = _ExactUNetwork(problem)
        self.p_net = _ExactPNetwork(problem, indices)
        self.h_net = _ExactHNetwork(problem, indices)
        self.t_net = _ExactTNetwork(problem, indices)


def test_exact_fourth_symmetrization_and_biharmonic_contraction():
    indices = SymmetricIndices.build(8)
    problem = ManufacturedBiharmonicProblem(8, indices)
    x = torch.rand(19, 8, dtype=torch.float64) * 2.0 - 1.0
    dt = exact_dt(problem, indices, x)
    torch.testing.assert_close(
        symmetric_fourth_compressed(dt, indices),
        problem.exact_fourth_compressed(x),
        rtol=1e-14,
        atol=1e-14,
    )
    torch.testing.assert_close(
        biharmonic_from_dt(dt, indices), problem.forcing(x), rtol=1e-14, atol=1e-14
    )


def test_laplacian_and_gradient_laplacian_contractions():
    indices = SymmetricIndices.build(4)
    problem = ManufacturedBiharmonicProblem(4, indices)
    x = torch.rand(19, 4, dtype=torch.float64) * 2.0 - 1.0

    torch.testing.assert_close(
        laplacian_from_h(problem.exact_hessian_compressed(x), indices),
        -(problem.frequency**2) * problem.exact_u(x),
        rtol=1e-14,
        atol=1e-14,
    )
    torch.testing.assert_close(
        gradient_laplacian_from_t(problem.exact_third_compressed(x), indices),
        -(problem.frequency**2) * problem.exact_gradient(x),
        rtol=1e-14,
        atol=1e-14,
    )


def test_exact_four_network_mixed_residuals_and_all_metrics_are_roundoff_zero():
    indices = SymmetricIndices.build(4)
    problem = ManufacturedBiharmonicProblem(4, indices)
    model = _ExactMIMbModel(problem, indices)
    x = torch.rand(23, 4, dtype=torch.float64) * 2.0 - 1.0
    residuals = compute_mixed_residuals(model, x, indices)
    torch.testing.assert_close(residuals.r01, torch.zeros_like(residuals.r01))
    torch.testing.assert_close(residuals.r12, torch.zeros_like(residuals.r12))
    torch.testing.assert_close(residuals.r23, torch.zeros_like(residuals.r23))
    metrics = evaluate_metrics(model, problem, indices, x)
    for name in (
        "e0",
        "e1",
        "e2",
        "e3",
        "e4",
        "u_relative_l2",
        "nabla_u_relative_l2",
        "laplace_u_relative_l2",
        "nabla_laplace_u_relative_l2",
        "laplace2_u_relative_l2",
        "e_biharmonic",
    ):
        assert metrics[name] < 2e-15


def test_clamped_boundary_data_and_balanced_face_counts():
    dim = 8
    indices = SymmetricIndices.build(dim)
    problem = ManufacturedBiharmonicProblem(dim, indices)
    samples = sample_balanced_boundary(6000, dim, -1.0, 1.0, 7, "cpu", torch.float64)
    counts = torch.bincount(samples.face_ids, minlength=2 * dim)
    assert torch.equal(counts, torch.full((2 * dim,), 375))
    analytic_normal = (problem.exact_gradient(samples.points) * samples.normals).sum(
        dim=1, keepdim=True
    )
    torch.testing.assert_close(analytic_normal, torch.zeros_like(analytic_normal), atol=1e-14, rtol=0)
    torch.testing.assert_close(
        problem.boundary_normal_derivative(samples.points, samples.normals),
        torch.zeros(6000, 1, dtype=torch.float64),
    )
