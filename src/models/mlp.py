import numpy as np
import torch
import torch.nn as nn

from models.base_regressor import BaseRegressor
import networks as networks

N_BOUND = -30 if torch.get_default_dtype() == torch.float64 else -20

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

    def train_one_epoch(self):
        # create list to save train_loss
        train_losses = np.array([])
        
        # iterate batch wise over input
        for batch_id, x in enumerate(self.train_loader):

            self.optimizer.zero_grad()

            # calculate batch loss
            loss, d_results = self.batch_loss(x)

            if np.isfinite(loss.item()):
                loss.backward()
                self.optimizer.step()
                train_losses = np.append(train_losses, loss.item())

                if self.use_scheduler:
                    self.scheduler.step()
            else:
                print(f"train_model: Unstable loss. Skipped backprop for epoch {self.epoch}, batch_id {batch_id}")
            
            if self.log:
                self.logger.add_scalar("train_losses", loss.item(), 
                                       batch_id + len(self.train_losses_epoch)*self.n_trainbatches)
                for key, val in d_results.items():
                    self.logger.add_scalar(key, val, 
                                        batch_id + len(self.train_losses_epoch)*self.n_trainbatches)

        self.train_losses_epoch = np.append(self.train_losses_epoch, train_losses.mean())
        self.train_losses = np.concatenate([self.train_losses, train_losses], axis=0)
        if self.log:
            self.logger.add_scalar("train_losses_epoch", self.train_losses_epoch[-1], self.epoch)
            if self.use_scheduler:
                self.logger.add_scalar("learning_rate_epoch", self.scheduler.get_last_lr()[0],
                                       self.epoch)

    def batch_loss(self, x):
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)
    
        pred = self.net(features)
        if self.params.get('no_stoch', False):
            mu = pred[:,0]
            logsigma2 = torch.zeros_like(mu)
        else:
            mu, logsigma2 = pred[:,0], pred[:,1]
        logsigma2 = logsigma2.clamp(N_BOUND, 11)
        reco = (mu-truth.squeeze())**2
        amp_loss = 0.5*(reco/logsigma2.exp() + logsigma2) + 0.5 * np.log(2.0 * np.pi)  # constant

        loss = torch.mean(amp_loss)

        d_result = {'reco': reco.mean().item(), 'logl': amp_loss.mean().item(), 'logsigma2': logsigma2.mean().item()}
        return loss, d_result

    def get_inputs(self, x):#TODO: add weights if needed
        features = x[0]
        amplitude = x[1]
        return features, amplitude
    
    @torch.inference_mode()
    def pred_batch(self, x):
        features, amps = self.get_inputs(x)

        pred = self.net(features)

        return pred.cpu().numpy(), amps.cpu().numpy()

    @torch.inference_mode()
    def get_preds_sigmas(self, data_loader):
        mean = np.array([])
        amps_true = np.array([])
        sigmas2_list = np.array([])
        for batch_id, x in enumerate(data_loader):
            features, truth = self.get_inputs(x)

            pred = self.net(features)
            if self.params.get('no_stoch', False):
                mu = pred[:,0]
                logsigma2 = torch.zeros_like(mu)
            else:
                mu, logsigma2 = pred[:,0], pred[:,1]
            
            logsigma2 = logsigma2.clip(N_BOUND, 11)
            sigmas2 = torch.exp(logsigma2)
            
            amps_true = np.append(amps_true, truth.detach().cpu().numpy())
            mean = np.append(mean, mu.detach().cpu().numpy())
            sigmas2_list = np.append(sigmas2_list, sigmas2.detach().cpu().numpy())

        print("shape of predictions: ", mean.shape)
        return mean.reshape(-1, 1), sigmas2_list.reshape(-1, 1), amps_true
 
