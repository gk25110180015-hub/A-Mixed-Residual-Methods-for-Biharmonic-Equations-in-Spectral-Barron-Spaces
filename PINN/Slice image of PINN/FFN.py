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

class ReLU4(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 4

class ReLU5(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 5

class ReLUpower6(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 6

class ReLUpower7(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 7

class ReLUpower8(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 8

class ReLUpower9(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 9
class FFN(nn.Module):

    def __init__(self, input_dim, output_dim, hidden_layers, hidden_features,activation='relu2'):
        super(FFN, self).__init__()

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
            'relu4':ReLU4(),
            'relu5':ReLU5(),
            'relu6':ReLUpower6(),
            'relu7':ReLUpower7(),
            'relu8':ReLUpower8(),
            'relu9':ReLUpower9(),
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