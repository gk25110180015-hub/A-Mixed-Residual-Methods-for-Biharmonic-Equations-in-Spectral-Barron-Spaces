import torch
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

class ReLU2(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 2

class ReLU3(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 3

class ReLU5(nn.Module):
    def forward(self, x):
        # Normalized ReLU^5: sigma(x) = ReLU(x)^5 / 5!
        return F.relu(x) ** 5 / 120.0

class FFN(nn.Module):

    def __init__(self, input_dim, output_dim, hidden_layers, hidden_features,activation='relu2'):
        super(FFN, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_layers = hidden_layers
        self.activation_name = activation

        activation_dict = {
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(),
            'sigmoid': nn.Sigmoid(),
            'elu': nn.ELU(),
            'gelu': nn.GELU(),
            'silu': nn.SiLU(),
            'identity': nn.Identity(),
            'relu2':ReLU2(),
            'relu3':ReLU3(),
            'relu5':ReLU5()
        }

        self.activation = activation_dict[activation]

        layers = []
        layers.append(nn.Linear(input_dim, hidden_features))
        layers.append(self.activation)

        for _ in range(hidden_layers):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(self.activation)

        layers.append(nn.Linear(hidden_features, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def _single_hidden_relu5_terms(self, x):
        """Return the output and sigma'(W1 x + b1) for a one-hidden-layer ReLU5/5! net."""
        if self.hidden_layers != 0 or self.activation_name != 'relu5':
            raise ValueError(
                "Explicit spatial derivatives require hidden_layers=0 and "
                "activation='relu5'."
            )

        input_layer = self.network[0]
        output_layer = self.network[2]
        pre_activation = input_layer(x)
        relu_z = F.relu(pre_activation)

        # sigma(z) = ReLU(z)^5 / 5!, sigma'(z) = ReLU(z)^4 / 4!.
        sigma_prime = relu_z.pow(4) / 24.0
        hidden = sigma_prime * relu_z / 5.0
        output = output_layer(hidden)
        return output, sigma_prime, input_layer, output_layer

    def forward_with_explicit_gradient(self, x):
        """Evaluate a scalar network and its explicit gradient with respect to x."""
        if self.output_dim != 1:
            raise ValueError(
                "Explicit gradient requires a scalar-output network (output_dim=1)."
            )

        output, sigma_prime, input_layer, output_layer = (
            self._single_hidden_relu5_terms(x)
        )
        gradient = (sigma_prime * output_layer.weight[0]) @ input_layer.weight
        return output, gradient

    def forward_with_explicit_divergence(self, x):
        """Evaluate a vector network and its explicit divergence with respect to x."""
        if self.output_dim != self.input_dim:
            raise ValueError(
                "Explicit divergence requires output_dim == input_dim."
            )

        output, sigma_prime, input_layer, output_layer = (
            self._single_hidden_relu5_terms(x)
        )
        trace_coefficient = (
            output_layer.weight.transpose(0, 1) * input_layer.weight
        ).sum(dim=1)
        divergence = (sigma_prime * trace_coefficient).sum(dim=1, keepdim=True)
        return output, divergence
