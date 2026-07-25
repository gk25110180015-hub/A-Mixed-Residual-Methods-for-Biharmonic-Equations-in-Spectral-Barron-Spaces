"""Manual loss/parameter gradients for the one-hidden-layer ReLU5/5! MIM model.

The L-BFGS closure uses this module without autograd or ``Tensor.backward``.
On a CUDA installation with a working Triton/Inductor backend, ``torch.compile``
can fuse the ReLU polynomial, its derivatives, residuals, and elementwise VJP
operations around the GEMMs.  The same formulas have an eager fallback.
"""

import importlib.util
import warnings

import torch
import torch.nn.functional as F


def _activation_terms(x, weight, bias):
    """Compute sigma, sigma', sigma'' for sigma(z)=ReLU(z)^5/5!."""
    z = F.linear(x, weight, bias)
    relu_z = torch.clamp_min(z, 0.0)
    relu_z2 = relu_z * relu_z
    relu_z3 = relu_z2 * relu_z
    relu_z4 = relu_z2 * relu_z2
    sigma_prime = relu_z4 / 24.0
    sigma = sigma_prime * relu_z / 5.0
    sigma_second = relu_z3 / 6.0
    return sigma, sigma_prime, sigma_second


def _output_activation_terms(x, weight, bias):
    """Compute only sigma and sigma' for an output-only network evaluation."""
    z = F.linear(x, weight, bias)
    relu_z = torch.clamp_min(z, 0.0)
    relu_z2 = relu_z * relu_z
    sigma_prime = (relu_z2 * relu_z2) / 24.0
    sigma = sigma_prime * relu_z / 5.0
    return sigma, sigma_prime


def _activation_derivative_terms(x, weight, bias):
    """Compute sigma' and sigma'' without materializing the unused sigma."""
    z = F.linear(x, weight, bias)
    relu_z = torch.clamp_min(z, 0.0)
    relu_z2 = relu_z * relu_z
    sigma_prime = (relu_z2 * relu_z2) / 24.0
    sigma_second = (relu_z2 * relu_z) / 6.0
    return sigma_prime, sigma_second


def _scalar_forward(x, weight_1, bias_1, weight_2, bias_2):
    sigma, sigma_prime, sigma_second = _activation_terms(x, weight_1, bias_1)
    output = F.linear(sigma, weight_2, bias_2)
    gradient = (sigma_prime * weight_2[0]) @ weight_1
    return output, gradient, sigma, sigma_prime, sigma_second


def _scalar_gradient_forward(x, weight_1, bias_1, weight_2):
    """Evaluate only grad_x(phi); phi itself is unused at collocation points."""
    sigma_prime, sigma_second = _activation_derivative_terms(x, weight_1, bias_1)
    gradient = (sigma_prime * weight_2[0]) @ weight_1
    return gradient, sigma_prime, sigma_second


def _vector_forward(x, weight_1, bias_1, weight_2, bias_2):
    sigma, sigma_prime, sigma_second = _activation_terms(x, weight_1, bias_1)
    output = F.linear(sigma, weight_2, bias_2)
    trace_coefficient = (weight_2.transpose(0, 1) * weight_1).sum(dim=1)
    divergence = (sigma_prime * trace_coefficient).sum(dim=1, keepdim=True)
    return (
        output,
        divergence,
        sigma,
        sigma_prime,
        sigma_second,
        trace_coefficient,
    )


def _output_forward(x, weight_1, bias_1, weight_2, bias_2):
    sigma, sigma_prime = _output_activation_terms(x, weight_1, bias_1)
    output = F.linear(sigma, weight_2, bias_2)
    return output, sigma, sigma_prime


def _scalar_output_gradient_vjp(
    x,
    sigma,
    sigma_prime,
    sigma_second,
    weight_1,
    weight_2,
    grad_output,
    grad_gradient,
):
    """VJP for a scalar network output and its explicit input gradient."""
    grad_gradient_dot_w1 = grad_gradient @ weight_1.transpose(0, 1)

    grad_weight_2 = grad_output.transpose(0, 1) @ sigma
    grad_weight_2 = grad_weight_2 + (
        sigma_prime * grad_gradient_dot_w1
    ).sum(dim=0, keepdim=True)
    grad_bias_2 = grad_output.sum(dim=0)

    grad_z = (grad_output @ weight_2) * sigma_prime
    grad_z = grad_z + (
        grad_gradient_dot_w1 * weight_2[0] * sigma_second
    )
    grad_weight_1 = grad_z.transpose(0, 1) @ x
    grad_weight_1 = grad_weight_1 + (
        sigma_prime.transpose(0, 1) @ grad_gradient
    ) * weight_2[0].unsqueeze(1)
    grad_bias_1 = grad_z.sum(dim=0)

    return grad_weight_1, grad_bias_1, grad_weight_2, grad_bias_2


def _scalar_gradient_vjp(
    x,
    sigma_prime,
    sigma_second,
    weight_1,
    weight_2,
    grad_gradient,
):
    """VJP optimized for grad_x(phi) when the collocation output is unused."""
    grad_gradient_dot_w1 = grad_gradient @ weight_1.transpose(0, 1)
    grad_weight_2 = (
        sigma_prime * grad_gradient_dot_w1
    ).sum(dim=0, keepdim=True)
    grad_bias_2 = torch.zeros_like(weight_2[:, 0])

    grad_z = grad_gradient_dot_w1 * weight_2[0] * sigma_second
    grad_weight_1 = grad_z.transpose(0, 1) @ x
    grad_weight_1 = grad_weight_1 + (
        sigma_prime.transpose(0, 1) @ grad_gradient
    ) * weight_2[0].unsqueeze(1)
    grad_bias_1 = grad_z.sum(dim=0)
    return grad_weight_1, grad_bias_1, grad_weight_2, grad_bias_2


def _vector_output_divergence_vjp(
    x,
    sigma,
    sigma_prime,
    sigma_second,
    trace_coefficient,
    weight_1,
    weight_2,
    grad_output,
    grad_divergence,
):
    """VJP for a vector network output and its explicit divergence."""
    grad_trace = (grad_divergence * sigma_prime).sum(dim=0)

    grad_weight_2 = grad_output.transpose(0, 1) @ sigma
    grad_weight_2 = grad_weight_2 + (
        weight_1 * grad_trace.unsqueeze(1)
    ).transpose(0, 1)
    grad_bias_2 = grad_output.sum(dim=0)

    grad_z = (grad_output @ weight_2) * sigma_prime
    grad_z = grad_z + (
        grad_divergence * trace_coefficient * sigma_second
    )
    grad_weight_1 = grad_z.transpose(0, 1) @ x
    grad_weight_1 = grad_weight_1 + (
        weight_2.transpose(0, 1) * grad_trace.unsqueeze(1)
    )
    grad_bias_1 = grad_z.sum(dim=0)

    return grad_weight_1, grad_bias_1, grad_weight_2, grad_bias_2


def _output_vjp(
    x,
    sigma,
    sigma_prime,
    weight_2,
    grad_output,
):
    """VJP for a network output when no spatial derivative is requested."""
    grad_weight_2 = grad_output.transpose(0, 1) @ sigma
    grad_bias_2 = grad_output.sum(dim=0)
    grad_z = (grad_output @ weight_2) * sigma_prime
    grad_weight_1 = grad_z.transpose(0, 1) @ x
    grad_bias_1 = grad_z.sum(dim=0)
    return grad_weight_1, grad_bias_1, grad_weight_2, grad_bias_2


def _add_parameter_grads(first, second):
    return tuple(left + right for left, right in zip(first, second))


def _manual_mim_loss_and_grads(
    parameters,
    x_colloc,
    f_true,
    x_boundary,
    normals,
    g_true,
    h_true,
    loss_weights,
):
    """Return total MIM loss and all 16 parameter gradients explicitly."""
    (
        phi0_w1, phi0_b1, phi0_w2, phi0_b2,
        psi0_w1, psi0_b1, psi0_w2, psi0_b2,
        phi1_w1, phi1_b1, phi1_w2, phi1_b2,
        psi1_w1, psi1_b1, psi1_w2, psi1_b2,
    ) = parameters
    lambda_1, lambda_2, lambda_3, lambda_4, lambda_bc1, lambda_bc2 = (
        loss_weights
    )

    grad_phi0, phi0_sigma_p, phi0_sigma_pp = _scalar_gradient_forward(
        x_colloc, phi0_w1, phi0_b1, phi0_w2
    )
    (
        psi0,
        div_psi0,
        psi0_sigma,
        psi0_sigma_p,
        psi0_sigma_pp,
        psi0_trace,
    ) = _vector_forward(x_colloc, psi0_w1, psi0_b1, psi0_w2, psi0_b2)
    phi1, grad_phi1, phi1_sigma, phi1_sigma_p, phi1_sigma_pp = _scalar_forward(
        x_colloc, phi1_w1, phi1_b1, phi1_w2, phi1_b2
    )
    (
        psi1,
        div_psi1,
        psi1_sigma,
        psi1_sigma_p,
        psi1_sigma_pp,
        psi1_trace,
    ) = _vector_forward(x_colloc, psi1_w1, psi1_b1, psi1_w2, psi1_b2)

    phi0_boundary, phi0_boundary_sigma, phi0_boundary_sigma_p = _output_forward(
        x_boundary, phi0_w1, phi0_b1, phi0_w2, phi0_b2
    )
    psi0_boundary, psi0_boundary_sigma, psi0_boundary_sigma_p = _output_forward(
        x_boundary, psi0_w1, psi0_b1, psi0_w2, psi0_b2
    )
    dn_phi0 = (psi0_boundary * normals).sum(dim=1, keepdim=True)

    residual_1 = div_psi1 - f_true
    residual_2 = psi1 - grad_phi1
    residual_3 = phi1 - div_psi0
    residual_4 = psi0 - grad_phi0
    residual_bc1 = phi0_boundary - g_true
    residual_bc2 = dn_phi0 - h_true

    loss_1 = (residual_1 * residual_1).mean()
    loss_2 = (residual_2 * residual_2).mean()
    loss_3 = (residual_3 * residual_3).mean()
    loss_4 = (residual_4 * residual_4).mean()
    loss_bc1 = (residual_bc1 * residual_bc1).mean()
    loss_bc2 = (residual_bc2 * residual_bc2).mean()
    total_loss = (
        lambda_1 * loss_1
        + lambda_2 * loss_2
        + lambda_3 * loss_3
        + lambda_4 * loss_4
        + lambda_bc1 * loss_bc1
        + lambda_bc2 * loss_bc2
    )

    grad_div_psi1 = (2.0 * lambda_1 / residual_1.numel()) * residual_1
    grad_psi1 = (2.0 * lambda_2 / residual_2.numel()) * residual_2
    grad_grad_phi1 = -grad_psi1

    grad_phi1 = (2.0 * lambda_3 / residual_3.numel()) * residual_3
    grad_div_psi0 = -grad_phi1

    grad_psi0 = (2.0 * lambda_4 / residual_4.numel()) * residual_4
    grad_grad_phi0 = -grad_psi0

    grad_phi0_boundary = (
        2.0 * lambda_bc1 / residual_bc1.numel()
    ) * residual_bc1
    grad_dn_phi0 = (2.0 * lambda_bc2 / residual_bc2.numel()) * residual_bc2
    grad_psi0_boundary = grad_dn_phi0 * normals

    phi0_grads = _scalar_gradient_vjp(
        x_colloc,
        phi0_sigma_p,
        phi0_sigma_pp,
        phi0_w1,
        phi0_w2,
        grad_grad_phi0,
    )
    phi0_boundary_grads = _output_vjp(
        x_boundary,
        phi0_boundary_sigma,
        phi0_boundary_sigma_p,
        phi0_w2,
        grad_phi0_boundary,
    )
    phi0_grads = _add_parameter_grads(phi0_grads, phi0_boundary_grads)

    psi0_grads = _vector_output_divergence_vjp(
        x_colloc,
        psi0_sigma,
        psi0_sigma_p,
        psi0_sigma_pp,
        psi0_trace,
        psi0_w1,
        psi0_w2,
        grad_psi0,
        grad_div_psi0,
    )
    psi0_boundary_grads = _output_vjp(
        x_boundary,
        psi0_boundary_sigma,
        psi0_boundary_sigma_p,
        psi0_w2,
        grad_psi0_boundary,
    )
    psi0_grads = _add_parameter_grads(psi0_grads, psi0_boundary_grads)

    phi1_grads = _scalar_output_gradient_vjp(
        x_colloc,
        phi1_sigma,
        phi1_sigma_p,
        phi1_sigma_pp,
        phi1_w1,
        phi1_w2,
        grad_phi1,
        grad_grad_phi1,
    )
    psi1_grads = _vector_output_divergence_vjp(
        x_colloc,
        psi1_sigma,
        psi1_sigma_p,
        psi1_sigma_pp,
        psi1_trace,
        psi1_w1,
        psi1_w2,
        grad_psi1,
        grad_div_psi1,
    )

    return total_loss, phi0_grads + psi0_grads + phi1_grads + psi1_grads


class FusedMIMLBFGSEvaluator:
    """Compute and install L-BFGS gradients without autograd/backward."""

    def __init__(
        self,
        data,
        lambda_bc1=1000.0,
        lambda_bc2=1000.0,
        lambda_1=200.0,
        lambda_2=100.0,
        lambda_3=100.0,
        lambda_4=1.0,
        use_compile=True,
    ):
        self.x_colloc = data.X_colloc.detach()
        self.f_true = data.f_values.detach()
        self.x_boundary = data.X_boundary.detach()
        self.normals = data.N_boundary.detach()
        self.g_true = data.g_u_values.detach()
        self.h_true = data.g_dn_values.detach()
        self.loss_weights = tuple(
            torch.as_tensor(value, dtype=self.x_colloc.dtype, device=self.x_colloc.device)
            for value in (
                lambda_1,
                lambda_2,
                lambda_3,
                lambda_4,
                lambda_bc1,
                lambda_bc2,
            )
        )

        self._evaluator = _manual_mim_loss_and_grads
        self._compiled = False
        self.backend = "manual-eager"

        triton_available = importlib.util.find_spec("triton") is not None
        can_compile = (
            use_compile
            and self.x_colloc.device.type == "cuda"
            and hasattr(torch, "compile")
            and triton_available
        )
        if can_compile:
            try:
                self._evaluator = torch.compile(
                    _manual_mim_loss_and_grads,
                    fullgraph=True,
                    dynamic=False,
                    options={
                        "max_autotune": True,
                        "max_autotune_gemm": True,
                        "epilogue_fusion": True,
                        "shape_padding": True,
                    },
                )
                self._compiled = True
                self.backend = "torch.compile/Inductor-Triton (max-autotune)"
            except Exception as exc:
                warnings.warn(
                    f"Unable to initialize Inductor/Triton fusion; using manual eager "
                    f"L-BFGS gradients instead: {exc}",
                    RuntimeWarning,
                )

    @staticmethod
    def _validate_models(models):
        expected_output_dims = (1, models[0].input_dim, 1, models[0].input_dim)
        for model, expected_output_dim in zip(models, expected_output_dims):
            if model.hidden_layers != 0 or model.activation_name != "relu5":
                raise ValueError(
                    "Fused L-BFGS requires hidden_layers=0 and activation='relu5'."
                )
            if model.output_dim != expected_output_dim:
                raise ValueError("Unexpected scalar/vector MIM network output dimension.")

    def _arguments(self, parameters):
        return (
            parameters,
            self.x_colloc,
            self.f_true,
            self.x_boundary,
            self.normals,
            self.g_true,
            self.h_true,
            self.loss_weights,
        )

    def value_and_set_grad(self, model_phi_0, model_psi_0, model_phi_1, model_psi_1):
        models = (model_phi_0, model_psi_0, model_phi_1, model_psi_1)
        self._validate_models(models)
        parameters = tuple(parameter for model in models for parameter in model.parameters())
        if len(parameters) != 16:
            raise ValueError("Expected exactly four parameters per one-hidden-layer network.")

        with torch.no_grad():
            try:
                loss, gradients = self._evaluator(*self._arguments(parameters))
            except Exception as exc:
                if not self._compiled:
                    raise
                warnings.warn(
                    f"Inductor/Triton fusion failed at runtime; falling back to manual "
                    f"eager L-BFGS gradients: {exc}",
                    RuntimeWarning,
                )
                self._evaluator = _manual_mim_loss_and_grads
                self._compiled = False
                self.backend = "manual-eager"
                loss, gradients = self._evaluator(*self._arguments(parameters))

            for parameter, gradient in zip(parameters, gradients):
                parameter.grad = gradient.contiguous()

        return loss
