import math
import torch
import torch.nn as nn
from itertools import pairwise

from vblinear import VBLinear
from mlp import SimpleBlock, StackedLinear

class SimpleMLP(nn.Module):
    """
    Simple feedforward network
    """
    def __init__(self, params):
        """
        params: dicitionary with parameters
        """
        super().__init__()
        self.params = params

        defaults = {
            'input_dim': 20,
            'output_dim': 1,
            'hidden_dim': [256, 256, 256],
            'bayesian': False,
            'repulsive': False,
            'channels': None,
            'activation': 'nn.ReLU',
            'dropout': 0.0,
            'init': 'kaiming',
            'bay_prior_prec': 1.0,
            'bay_std_init': -9,
            }

        for k, p in defaults.items():
            setattr(self, k, self.params[k] if k in params else p)

        self.activation = eval(self.activation)
            
        all_dims = [self.input_dim] + self.hidden_dim
        if self.bayesian:
            layer_type = VBLinear
        elif self.repulsive:
            layer_type = StackedLinear
        else:
            layer_type = nn.Linear
        
        self.blocks = nn.ModuleList([
            SimpleBlock(n, m, bayesian=self.bayesian, repulsive=self.repulsive, channels=self.channels, 
                            activation=self.activation, dropout=self.dropout, init=self.init,
                            bay_prior_prec=self.bay_prior_prec, bay_std_init=self.bay_std_init) for i, (n, m) in enumerate(pairwise(all_dims))
            ])
        
        self.output_layer = layer_type(all_dims[-1], self.output_dim, self.channels, init=self.init) if self.repulsive \
                                else layer_type(all_dims[-1], self.output_dim)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.output_layer(x)
        return x
