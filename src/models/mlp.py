import numpy as np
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

    @torch.inference_mode()
    def validate_one_epoch(self):

        val_losses = np.array([])
        # iterate batch wise over input
        for batch_id, x in enumerate(self.val_loader):

            # calculate batch loss
            loss, d_results = self.batch_loss(x)
            val_losses = np.append(val_losses, loss.item())

        self.val_losses_epoch = np.append(self.val_losses_epoch, val_losses.mean())
        self.val_losses = np.concatenate([self.val_losses, val_losses], axis=0)
        if self.log:
            self.logger.add_scalar("val_losses_epoch", self.val_losses_epoch[-1], self.epoch)


    def batch_loss(self, x):
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)
    
        pred = self.net(features)
        if self.params.get('no_stoch', False):
            mu = pred[:,0]
            logsigma2 = torch.ones_like(mu)
        else:
            mu, logsigma2 = pred[:,0], pred[:,1]
        logsigma2 = logsigma2.clamp(-20, 11)
        reco = (mu[:,None]-truth)**2
        amp_loss = 0.5*(reco/logsigma2.exp() + logsigma2)
        loss = torch.mean(amp_loss)

        d_result = {'reco': reco.mean().item(), 'logl': amp_loss.mean().item()}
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
    def predict_werrors(self, data_loader):
        mean = np.array([])
        amps_true = np.array([])
        sigmas2_list = np.array([])
        for batch_id, x in enumerate(data_loader):
            # calculate prediction similar to pred_batch function
            features, amp_batch = self.get_inputs(x)
        
            # self.enable_map()
            pred_batch = self.net(features)

            if self.params.get('no_stoch', False):
                mu = pred_batch[:,0]
                logsigma2 = torch.ones_like(mu)
            else:
                mu, logsigma2 = pred_batch[:,0], pred_batch[:,1]

            logsigma2 = logsigma2.clip(-20, 11)

            sigmas2 = torch.exp(logsigma2)
 
            # amps_pred = np.append(amps_pred, pred_batch)
            amps_true = np.append(amps_true, amp_batch.detach().cpu().numpy())
            mean = np.append(mean, mu.detach().cpu().numpy())
            sigmas2_list = np.append(sigmas2_list, sigmas2.detach().cpu().numpy())

            means = np.stack((mean, mean), axis=1)
            sigmas2_lists = np.stack((sigmas2_list, sigmas2_list), axis=1)

            dummy_features = np.empty(1)
            for fn in self.transforms[::-1]:
                #this gives access to original means before postprocessing
                dummy_features, sigmas2_lists = fn(dummy_features, means, rev=True, is_sigma=True, sigmas2=sigmas2_lists)

                dummy_features, means = fn(dummy_features, means, rev=True)
                dummy_features, amps_true = fn(dummy_features, amps_true, rev=True)

        return means, sigmas2_lists, amps_true
