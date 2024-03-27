import torch
import torch.nn as nn
from itertools import pairwise

from src.vblinear import VBLinear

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
            }

        for k, p in defaults.items():
            setattr(self, k, self.params[k] if k in params else p)
            
        all_dims = [self.input_dim] + self.hidden_dim
        layer_type = VBLinear if self.bayesian else nn.Linear
        
        self.blocks = nn.ModuleList([
            SimpleBlock(n, m, bayesian=self.bayesian) for i, (n, m) in enumerate(pairwise(all_dims))
            ])
        
        self.output_layer = layer_type(all_dims[-1], self.output_dim)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.output_layer(x)
        return x

class SimpleBlock(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.0, activation=nn.ReLU, bayesian=False):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.bayesian = bayesian
        self.dropout = dropout

        self.linear = VBLinear(self.input_dim, self.output_dim) if self.bayesian \
                                else nn.Linear(self.input_dim, self.output_dim)
        self.activation = activation()
        self.dropout = nn.Dropout(self.dropout)
        #mayba add normalization layer

    def forward(self, x):
        x = self.linear(x)
        x = self.activation(x)
        if self.dropout != 0:
            x = self.dropout(x)
        return x
