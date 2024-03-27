import torch
import torch.nn as nn

from src.models.base_regressor import BaseRegressor
import src.networks as networks

class MLP(BaseRegressor):
    """
    Simple MLP class for regression
    """
    def __init__(self, params, device, doc):
        super().__init__(params, device, doc)

    def define_model(self, ):
        """
        Build the network
        """
        net = self.params.get("network", "Mlp")
        try:
            return getattr(networks, net)(self.params).to(self.device)
        except AttributeError:
            raise NotImplementedError(f"build_model: Network class {net} not recognised")

    def batch_loss(self, x):
        raise NotImplementedError

    def pred_batch(self, ):
        raise NotImplementedError
