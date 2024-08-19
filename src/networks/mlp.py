import math
import torch
import torch.nn as nn
from itertools import pairwise

from vblinear import VBLinear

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
                            activation=self.activation, dropout=self.dropout, bay_prior_prec=self.bay_prior_prec,
                        bay_std_init=self.bay_std_init) for i, (n, m) in enumerate(pairwise(all_dims))
            ])
        
        self.output_layer = layer_type(all_dims[-1], self.output_dim, self.channels) if self.repulsive \
                                else layer_type(all_dims[-1], self.output_dim)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.output_layer(x)
        return x

class SimpleBlock(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.0, activation=nn.ReLU, bayesian=False,
                        repulsive=False, channels=None, bay_prior_prec=1.0, bay_std_init=-9.0):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.bayesian = bayesian
        self.repulsive = repulsive
        self.dropout = dropout
        if self.bayesian:
            self.linear = VBLinear(self.input_dim, self.output_dim, prior_prec=bay_prior_prec, std_init=bay_std_init)
        elif self.repulsive:
            self.linear = StackedLinear(self.input_dim, self.output_dim, channels)
        else:
            self.linear = nn.Linear(self.input_dim, self.output_dim)
        self.activation = activation()
        self.dropout = nn.Dropout(self.dropout)
        #mayba add normalization layer

    def forward(self, x):
        x = self.linear(x)
        x = self.activation(x)
        if self.dropout != 0:
            x = self.dropout(x)
        return x

class StackedLinear(nn.Module):
    "Efficient implementation of linear layers for ensembles of networks"
    def __init__(self, in_features, out_features, channels):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features 
        self.channels = channels
        self.weight = nn.Parameter(torch.empty((channels, out_features, in_features))) 
        self.bias = nn.Parameter(torch.empty((channels, out_features)))
        self.reset_parameters() 
    
    def reset_parameters(self): 
        for i in range(self.channels): 
            torch.nn.init.kaiming_uniform_(self.weight[i], a=math.sqrt(5)) 
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight[i]) 
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0 
            torch.nn.init.uniform_(self.bias[i], -bound, bound) 
    
    def forward(self, input): 
        return torch.baddbmm(self.bias[:,None,:], input, self.weight.transpose(1,2)) 
