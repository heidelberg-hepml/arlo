import torch
import torch.nn as nn
from .KAN_repos.katrational import KAT_Group


def switchable_activation(
    activation: str = 'gelu', 
    num_groups: int = 1,
    datatype: str = 'float'
):
    match activation:
        case 'relu':
            return nn.ReLU()
        case 'gelu':
            return nn.GELU()
        case 'swish':
            return nn.SiLU()
        case 'mish':
            return nn.Mish()
        case 'leakyrelu':
            return nn.LeakyReLU()
        case 'sigmoid':
            return nn.Sigmoid()
        case 'tanh':
            return nn.Tanh()
        case 'elu':
            return nn.ELU()
        case 'KAN':
            if torch.get_default_dtype() == torch.float64:
                return KAT_Group(
                    mode="gelu", 
                    num_groups=num_groups,
                    datatype="double"
                )
            elif torch.get_default_dtype() == torch.float32:
                return KAT_Group(
                    mode="gelu", 
                    num_groups=num_groups,
                    datatype="float"
                )
            else:
                raise ValueError(
                    f"Datatype {datatype} not supported")
        case _:
            raise ValueError(
                f"Activation function {activation} not supported")
