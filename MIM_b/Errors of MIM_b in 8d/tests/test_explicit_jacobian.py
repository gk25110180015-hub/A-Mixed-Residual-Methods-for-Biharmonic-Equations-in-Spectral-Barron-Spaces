import torch

from networks import Relu5Network


def test_explicit_jacobian_matches_jacrev_with_physical_scaling():
    torch.manual_seed(4)
    network = Relu5Network(
        input_dim=3,
        output_dim=5,
        hidden_width=12,
        domain_low=-2.0,
        domain_high=4.0,
        dtype=torch.float64,
    )
    x = torch.randn(7, 3, dtype=torch.float64)
    values, explicit = network.forward_with_jacobian(x)
    automatic = torch.vmap(torch.func.jacrev(lambda point: network(point[None])[0]))(x)
    assert values.shape == (7, 5)
    assert explicit.shape == (7, 5, 3)
    torch.testing.assert_close(explicit, automatic, rtol=2e-12, atol=2e-12)


def test_float64_evaluation_of_float32_parameters_is_supported():
    network = Relu5Network(2, 3, 8, -1.0, 1.0, torch.float32)
    values, jacobian = network.forward_with_jacobian(torch.zeros(4, 2, dtype=torch.float64))
    assert values.dtype == torch.float64
    assert jacobian.dtype == torch.float64

