import torch
import torch.nn as nn

from models.base_regressor import BaseRegressor
import networks as networks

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
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)

        pred = self.net(features)
        loss = torch.mean((pred - truth)**2)

        return loss

    def get_inputs(self, x):#TODO: add weights if needed
        features = x[0]
        amplitude = x[1]
        return features, amplitude

    @torch.inference_mode()
    def pred_batch(self, x):
        features, amps = self.get_inputs(x)

        pred = self.net(features)
        return pred.cpu().numpy(), amps.cpu().numpy()

    def plot_all(self, preds, truth):
        raise NotImplementedError

