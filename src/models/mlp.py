import torch
import torch.nn as nn

from models.base_regressor import BaseRegressor
from networks import *

class MLP(BaseRegressor):
    """
    Simple MLP class for regression
    """
    def __init__(self, params, device, doc):
        super().__init__(params, device, doc)
        self.bayesian = get(self.params, "bayesian", False)

    def define_model(self, ):
        """
        Build the network
        """
        net = get(self.params, "network", "Resnet")
        try:
            return getattr(Networks, network)(self.params).to(self.device)
        except AttributeError:
            raise NotImplementedError(f"build_model: Network class {network} not recognised")

    def batch_loss(self, x):
        raise NotImplementedError

    def eval_batch(self, ):
        raise NotImplementedError
