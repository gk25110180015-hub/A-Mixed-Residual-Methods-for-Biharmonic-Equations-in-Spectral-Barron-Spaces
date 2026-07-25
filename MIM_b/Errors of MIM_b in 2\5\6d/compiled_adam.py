"""A100-oriented compiled loss graph for the FP32 Adam phase."""

import importlib.util
import warnings

import torch

from loss import calculate_loss_components


class CompiledMIMAdamLoss:
    """Compile the pure loss graph; AOTAutograd compiles its backward graph too."""

    def __init__(self, data, use_compile=True):
        self.data_tensors = (
            data.X_colloc,
            data.f_values,
            data.X_boundary,
            data.N_boundary,
            data.g_u_values,
            data.g_dn_values,
        )
        self._evaluator = calculate_loss_components
        self._compiled = False
        self.backend = "eager"

        triton_available = importlib.util.find_spec("triton") is not None
        can_compile = (
            use_compile
            and data.X_colloc.device.type == "cuda"
            and hasattr(torch, "compile")
            and triton_available
        )
        if can_compile:
            try:
                # Compiling the tensor-only forward is more robust than passing an
                # optimizer into torch.compile. AOTAutograd builds a compiled VJP
                # when total_loss.backward() is invoked by the training loop.
                self._evaluator = torch.compile(
                    calculate_loss_components,
                    fullgraph=True,
                    dynamic=False,
                    mode="reduce-overhead",
                )
                self._compiled = True
                self.backend = "torch.compile/AOTAutograd-Inductor"
            except Exception as exc:
                warnings.warn(
                    f"Unable to initialize compiled Adam loss; using eager mode: {exc}",
                    RuntimeWarning,
                )

    def _components(self, models):
        return self._evaluator(*models, *self.data_tensors)

    def __call__(
        self,
        model_phi_0,
        model_psi_0,
        model_phi_1,
        model_psi_1,
        lambda_bc1=1000.0,
        lambda_bc2=1000.0,
        lambda_1=200.0,
        lambda_2=100.0,
        lambda_3=100.0,
        lambda_4=1.0,
        lambda_bc=None,
    ):
        if lambda_bc is not None:
            lambda_bc1 = lambda_bc2 = lambda_bc

        models = (model_phi_0, model_psi_0, model_phi_1, model_psi_1)
        try:
            components = self._components(models)
        except Exception as exc:
            if not self._compiled:
                raise
            warnings.warn(
                f"Compiled Adam graph failed at runtime; falling back to eager mode: {exc}",
                RuntimeWarning,
            )
            self._evaluator = calculate_loss_components
            self._compiled = False
            self.backend = "eager"
            components = self._components(models)

        loss_pde1, loss_comp1, loss_pde2, loss_comp2, loss_bc_u, loss_bc_dn = (
            components
        )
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
            "loss_bc_dn": loss_bc_dn,
        }
