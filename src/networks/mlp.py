import math
import torch
import torch.nn as nn
from itertools import pairwise

from vblinear import VBLinear
from .activation import switchable_activation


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
            "input_dim": 20,
            "output_dim": 1,
            "hidden_dim": [256, 256, 256],
            "bayesian_layers": [False, False, False],
            "bayesian_output_layer": False,
            "repulsive": False,
            "channels": None,
            "activation": "relu",
            "num_groups": 1,
            "dropout": 0.0,
            "init": "kaiming",
            "bay_prior_prec": 1.0,
            "bay_std_init": -9,
        }

        for k, p in defaults.items():
            setattr(self, k, self.params[k] if k in params else p)

        all_dims = [self.input_dim] + self.hidden_dim
        if self.bayesian_output_layer:
            layer_type = VBLinear
        elif self.repulsive:
            layer_type = StackedLinear
        else:
            layer_type = nn.Linear

        self.blocks = nn.ModuleList(
            [
                SimpleBlock(
                    n,
                    m,
                    bayesian=is_bayesian,
                    repulsive=self.repulsive,
                    channels=self.channels,
                    activation=self.activation,
                    num_groups=self.num_groups,
                    dropout=self.dropout,
                    init=self.init,
                    bay_prior_prec=self.bay_prior_prec,
                    bay_std_init=self.bay_std_init,
                )
                for (n, m), is_bayesian in zip(pairwise(all_dims), self.bayesian_layers)
            ]
        )

        self.output_layer = (
            layer_type(all_dims[-1], self.output_dim, self.channels, init=self.init)
            if self.repulsive
            else layer_type(all_dims[-1], self.output_dim)
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.output_layer(x)
        return x


class SimpleBlock(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        dropout=0.0,
        activation="relu",
        num_groups=1,
        bayesian=False,
        repulsive=False,
        channels=None,
        init="kaiming",
        bay_prior_prec=1.0,
        bay_std_init=-9.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.bayesian = bayesian
        self.repulsive = repulsive
        self.dropout = dropout
        if self.bayesian:
            self.linear = VBLinear(self.input_dim, self.output_dim, prior_prec=bay_prior_prec, std_init=bay_std_init)
        elif self.repulsive:
            self.linear = StackedLinear(self.input_dim, self.output_dim, channels, init=init)
        else:
            self.linear = nn.Linear(self.input_dim, self.output_dim)
        self.activation = switchable_activation(activation, num_groups=num_groups)
        self.dropout = nn.Dropout(self.dropout)
        # maybe add normalization layer

    def forward(self, x):
        x = self.linear(x)
        x = self.activation(x)
        if self.dropout != 0:
            x = self.dropout(x)
        return x


class StackedLinear(nn.Module):
    "Efficient implementation of linear layers for ensembles of networks"

    def __init__(self, in_features, out_features, channels, init="kaiming"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.channels = channels
        self.init = init
        self.weight = nn.Parameter(torch.empty((channels, out_features, in_features)))
        self.bias = nn.Parameter(torch.empty((channels, out_features)))
        self.reset_parameters()

    def reset_parameters(self):
        if self.init == "same":
            torch.nn.init.kaiming_uniform_(self.weight[0], a=math.sqrt(5))
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight[0])
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias[0], -bound, bound)
            for i in range(self.channels):
                with torch.no_grad():
                    self.weight[i].copy_(self.weight[0])
                    self.bias[i].copy_(self.bias[0])
        elif self.init == "kaiming":
            for i in range(self.channels):
                torch.nn.init.kaiming_uniform_(self.weight[i], a=math.sqrt(5))
                fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight[i])
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                torch.nn.init.uniform_(self.bias[i], -bound, bound)
        elif self.init == "vblinear":
            for i in range(self.channels):
                stdv = 1.0 / math.sqrt(self.weight.size(2))
                self.weight[i].data.normal_(0, stdv)
                self.bias[i].data.zero_()
        else:
            raise ValueError("Unknown initialization")

    def forward(self, input):
        return torch.baddbmm(self.bias[:, None, :], input, self.weight.transpose(1, 2))
