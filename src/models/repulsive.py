import math
import torch
import torch.nn as nn

from models.base_regressor import BaseRegressor
import networks as networks

class RepulsiveEnsemble(BaseRegressor):
    """
    Class which trains a repulsive ensemble
    """
    def __init__(self, params, device, doc):
        super().__init__(params, device, doc)

    def define_model(self, ):
        """
        Build the network
        """
        net = self.params.get("network", "Mlp")
        self.channels = self.params.get("channels", None)
        try:
            return getattr(networks, net)(self.params).to(self.device)
        except AttributeError:
            raise NotImplementedError(f"build_model: Network class {net} not recognised")

    def batch_loss(self, x):
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)
        features, truth = self.add_channels(features, truth)

        pred = self.net(features)
        mu, logsigma2 = pred[:,:,0], pred[:,:,1]

        amp_loss = 0.5*((mu-truth.squeeze())**2/logsigma2.squeeze().exp() + logsigma2.squeeze())
        # repulsive loss
        k = self.kernel(amp_loss, amp_loss.detach())

        amp_mean, amp_std = amp_loss.mean(dim=1), amp_loss.std(dim=1)
        loss = torch.sum(amp_mean + (k.sum(dim=1) / k.detach().sum(dim=1) - 1) / self.n_traindata, dim=0)
        return loss

    def get_inputs(self, x):#TODO: add weights if needed
        features = x[0]
        amplitude = x[1]
        return features, amplitude

    @torch.inference_mode()
    def pred_batch(self, x):
        features, amps = self.get_inputs(x)
        features, _ = self.add_channels(features, amps)
        
        pred = self.net(features)
        
        # approx map output
        pred = pred[:,:,0].mean(dim=0)
        return pred.cpu().numpy(), amps.cpu().numpy()

    def add_channels(self, features, truth):
        dims_f = features.shape
        dims_a = truth.shape
        tr_features = features[None, :, :].expand(self.channels, dims_f[0], dims_f[1])
        tr_amps = truth[None, :].expand(self.channels, dims_a[0], dims_a[1])
        return tr_features, tr_amps

    def kernel(self, x, y):
        "RBF kernel with median estimator"
        channels = len(x)
        dnorm2 = (x.reshape(channels,1,-1) - y.reshape(1,channels,-1)).square().sum(dim=2)
        sigma = torch.quantile(dnorm2.detach(), 0.5) / (2 * math.log(channels + 1))
        return torch.exp(- dnorm2 / (2*sigma))

