from typing import List

import numpy as np
import torch
from torch import nn

from .KAN_repos.efficient_kan import KAN


class SimpleKAN(nn.Module):
    """Efficient KAN.
    """

    def __init__(
        self, params
    ):
        super().__init__()
        self.params = params

        defaults = {
            'input_dim': 20,
            'output_dim': 1,
            'hidden_dim': [128, 128, 128],
            'bayesian_layers': [False, False, False],
            'repulsive': False,
            'channels': None,
            'activation': 'relu',
            'grid_size': 10,
            'spline_order': 3,
        }

        for k, p in defaults.items():
            setattr(self, k, self.params[k] if k in params else p)

        self.layers_hidden = [self.input_dim] + self.hidden_dim + [self.output_dim]

        self.kan = KAN(
            layers_hidden=self.layers_hidden,
            grid_size=self.grid_size,
            spline_order=self.spline_order
        )

    def forward(self, inputs: torch.Tensor):
        """Forward pass of KAN."""
        return self.kan(inputs)
