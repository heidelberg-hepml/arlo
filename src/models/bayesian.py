import math
import torch
import torch.nn as nn

from models.base_regressor import BaseRegressor
import networks as networks
from vblinear import VBLinear

class Bayesian(BaseRegressor):
    """
    Class which trains a Bayesian neural network
    """
    def __init__(self, params, device, doc):
        super().__init__(params, device, doc)


    def define_model(self, ):
        """
        Build the network
        """
        net = self.params.get("network", "Mlp")
        self.channels = self.params.get("channels", None)
        self.bayesian_layers = []
        try:
            net = getattr(networks, net)(self.params).to(self.device)
        except AttributeError:
            raise NotImplementedError(f"build_model: Network class {net} not recognised")
        
        for _, module in net.named_modules():
            if isinstance(module, VBLinear):
                self.bayesian_layers.append(module)
        return net

    def batch_loss(self, x):
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)

        pred = self.net(features)
        mu, logsigma2 = pred[:,0], pred[:,1]

        amp_loss = 0.5*((mu-truth)**2/logsigma2.exp() + logsigma2)
        kl_loss = self.get_kl()
        loss = (amp_loss).mean() + kl_loss/self.n_traindata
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

    def set_bayesian_std_grad(self, requires_grad):
        for layer in self.bayesian_layers:
            layer.logsig2_w.requires_grad = requires_grad

    def sample_random_state(self):
        return [layer.sample_random_state() for layer in self.bayesian_layers]

    def import_random_state(self, state):
        [layer.import_random_state(s) for layer, s in zip(self.bayesian_layers, state)]

    def get_kl(self):
        return sum(layer.KL() for layer in self.bayesian_layers)

    def enable_map(self):
        for layer in self.bayesian_layers:
            layer.enable_map()

    def disenable_map(self):
        for layer in self.bayesian_layers:
            layer.disenable_map()

    def reset_random(self):
        """ samples a new random state for the Bayesian layers """
        for layer in self.bayesian_layers:
            layer.reset_random()

    def batch_statistics(self, x):
        """
        Calculating mean and standard deviation per batch
        """
        #TODO - Check if working correctly
        features, amplitudes = self.get_inputs(x)        
        mean = []
        logstd = []
        predictions = []
        N_samp = 10
        self.sample_random_state()
        for _ in range(N_samp):
            pred = self.net(features)
            predictions.append(pred)
            mu, logsigma2 = pred[:,0], pred[:,1]
            mean.append(mu)
            logstd.append(logsigma2)
        
        predictions = torch.stack(predictions)
        pred_mean = torch.stack(mean)
        pred_std = torch.stack(logstd)
        N_amps = len(amplitudes)
        return N_samp, N_amps, pred_mean, pred_std
        
        
