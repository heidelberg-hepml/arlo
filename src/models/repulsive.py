import numpy as np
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
        self.beta = self.params.get("beta", 1)
        self.prior_width = self.params.get("prior_width", 1.0)
        self.h = self.params.get("h", None)
        print(f"INFO: repulsive term prefactor: beta = {self.beta}", flush=True)
        print(f"INFO: Gaussian prior width: sigma2 = {self.prior_width}", flush=True)
        print(f"INFO: length scale in kernel: h = {self.h}", flush=True)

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
        features, truth = self.add_channels(features, truth)

        pred = self.net(features)
        if self.params.get('no_stoch', False):
            mu = pred[:,:,0]
            logsigma2 = torch.ones_like(mu)
        else:
            mu, logsigma2 = pred[:,:,0], pred[:,:,1]

        reco = (mu - truth.squeeze())**2
        amp_loss = 0.5*(reco/logsigma2.exp() + logsigma2)
        # repulsive term
        k = self.kernel(amp_loss, amp_loss.detach(), sigma=self.h)
        
        amp_mean, amp_std = amp_loss.mean(dim=1), amp_loss.std(dim=1)
        loss = torch.sum(amp_mean + self.beta / self.n_traindata * (k.sum(dim=1) / k.detach().sum(dim=1) - 1), dim=0)

        loss_w = 1/(2*self.n_traindata*self.prior_width)*self.weight_norm(self.net)
        loss += loss_w
        d_result = {'reco': reco.mean().item(), 'logsigma2': logsigma2.mean().item(),
                    'logl': amp_loss.mean().item(), 'l2_norm': loss_w.item()} #TODO: add evaluation for ensemble
        return loss, d_result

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

    @torch.inference_mode()
    def predict_werrors(self, data_loader):
        mean_amps, sigmas2_stoch, sigmas2_stat, sigmas2_tot, true_amps = self.batch_statistics(data_loader)
        self.save_preds(mean_amps, true_amps, sigmas2_stoch, sigmas2_stat,
                        sigmas2_tot, label=data_loader.dataset.split, store=True)

        return mean_amps, sigmas2_stoch, sigmas2_stat, sigmas2_tot, true_amps

    def batch_statistics(self, data_loader):
        mean = np.empty((0, self.channels))
        amps_true = np.array([])
        sigmas2_list = np.empty((0, self.channels))
        for batch_id, x in enumerate(data_loader):
            features, truth = self.get_inputs(x)
            features, truth_wch = self.add_channels(features, truth)

            pred = self.net(features)
            if self.params.get('no_stoch', False):
                mu = pred[:,:,0]
                logsigma2 = torch.ones_like(mu)
            else:
                mu, logsigma2 = pred[:,:,0], pred[:,:,1]
            
            logsigma2 = logsigma2.clip(-20, 11)
            sigmas2 = torch.exp(logsigma2)
            
            amps_true = np.append(amps_true, truth.detach().cpu().numpy())
            mean = np.append(mean, mu.detach().cpu().numpy().T, axis=0)
            sigmas2_list = np.append(sigmas2_list, sigmas2.detach().cpu().numpy().T, axis=0)

        print("shape of predictions: ", mean.shape)
        dummy_features = np.empty(1)
        # save all preds and unc before postprocessing
        self.save_preds(mean, amps_true, sigmas2_list, label=f'all_raw_{data_loader.dataset.split}')

        # Get mean and std of the ensemble
        sigmas2_list = sigmas2_list.mean(-1)            # shape (data, )
        sigmas2_stat = np.var(mean, -1)
        sigmas2_tot = sigmas2_list + sigmas2_stat
        mean = mean.mean(-1)                        

        nll_syst = np.mean(0.5*(np.log(sigmas2_list) + (mean - amps_true)**2/sigmas2_list))
        nll_tot = np.mean(0.5*(np.log(sigmas2_tot) + (mean - amps_true)**2/sigmas2_tot))
        print("mean NLL before postprocessing w/ syst: ", nll_syst)
        print("mean NLL before postprocessing w/ syst+stat: ", nll_tot)

        # save mean preds and unc before postprocessing
        self.save_preds(mean, amps_true, sigmas2_list, sigmas2_stat, sigmas2_tot, 
                        label=f'mean_raw_{data_loader.dataset.split}')
        for fn in self.transforms[::-1]:
            #this gives access to original means before postprocessing
            dummy_features, sigmas2_list = fn(dummy_features, mean, rev=True, 
                                                        is_sigma=True, sigmas2=sigmas2_list) 
            dummy_features, sigmas2_stat = fn(dummy_features, mean, rev=True, 
                                                        is_sigma=True, sigmas2=sigmas2_stat)
            dummy_features, sigmas2_tot = fn(dummy_features, mean, rev=True, 
                                                        is_sigma=True, sigmas2=sigmas2_tot)

            dummy_features, mean = fn(dummy_features, mean, rev=True)
            dummy_features, amps_true = fn(dummy_features, amps_true, rev=True)
        
        print("shape after postprocessing: ", mean.shape, sigmas2_list.shape)
        return mean, sigmas2_list, sigmas2_stat, sigmas2_tot, amps_true

    def add_channels(self, features, truth):
        dims_f = features.shape
        dims_a = truth.shape
        tr_features = features[None, :, :].expand(self.channels, dims_f[0], dims_f[1])
        tr_amps = truth[None, :].expand(self.channels, dims_a[0], dims_a[1])
        return tr_features, tr_amps

    def kernel(self, x, y, sigma=None):
        "RBF kernel with median estimator"
        channels = len(x)
        dnorm2 = (x.reshape(channels,1,-1) - y.reshape(1,channels,-1)).square().sum(dim=2)
        if sigma is None:
            sigma = torch.quantile(dnorm2.detach(), 0.5) / (2 * math.log(channels + 1))
        else: 
            sigma = sigma
        return torch.exp(- dnorm2 / (2*sigma))

    def weight_norm(self, net):
        norm = 0
        for param in net.parameters():
            norm += (param ** 2).sum()
        return norm

