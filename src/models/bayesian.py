import math
import numpy as np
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

    def train_one_epoch(self):
        # create list to save train_loss
        train_losses = np.array([])
        #kl_term = np.array([])
        #reco = np.array([])
        
        self.enable_map()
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

    @torch.inference_mode()
    def predict(self, ):
    #TODO: Only the test dataset or everything?
        amps_pred = np.array([])
        amps_true = np.array([])
        for batch_id, x in enumerate(self.test_loader):
            
            batch_amps_pred, batch_amps_true = self.pred_batch(x)
            
            amps_pred = np.append(amps_pred, batch_amps_pred)
            amps_true = np.append(amps_true, batch_amps_true)

        # amps_pred, amps_true, amps_mean, amps_sigma2 = self.predict_werrors()
    

        dummy_features = np.empty(1)
        for fn in self.transforms[::-1]:
            dummy_features, amps_pred = fn(dummy_features, amps_pred, rev=True)
            dummy_features, amps_true = fn(dummy_features, amps_true, rev=True)

        return amps_pred, amps_true
        
    def batch_loss(self, x):
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)

        pred = self.net(features)
        
        mu, logsigma2 = pred[:,0], pred[:,1]

        logsigma2 = logsigma2.clamp(-20, 11)

        reco = (mu-truth)**2
        amp_loss = 0.5*(reco/logsigma2.exp() + logsigma2)
        kl_loss = self.get_kl()
        loss = (amp_loss).mean() + kl_loss/self.n_traindata

        d_result = {'kl': kl_loss.item(), 'reco': reco.mean().item(), 
                    'logl': amp_loss.mean().item(), 'logsigma2': logsigma2.mean().item()}
        
        return loss, d_result

    def get_inputs(self, x):#TODO: add weights if needed
        features = x[0]
        amplitude = x[1]
        return features, amplitude

    @torch.inference_mode()
    def pred_batch(self, x): # features in network, amps: target/truth
        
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

    @torch.inference_mode()
    def predict_werrors(self, ):
        all_amps_pred, all_amps_true, all_amps_mean, all_amps_std = [], [], [], []
        N_samp = self.params.get("n_sample", 1)

        for _ in range(N_samp):  # Loop over samples
            amps_pred, amps_true, amps_mean, amps_std = [], [], [], []
            for batch_id, x in enumerate(self.test_loader):
                batch_amps_pred, batch_amps_true, batch_mean, batch_std = self.batch_statistics(x)  # Run the batch statistics

                # append values from each batch, use list functions for correct shape
                amps_pred.extend(batch_amps_pred)
                amps_true.extend(batch_amps_true)
                amps_mean.extend(batch_mean)
                amps_std.extend(batch_std)

            # Convert lists to numpy arrays for transformation
            # Append the results of this sample to the main lists
            all_amps_pred.append(np.array(amps_pred))
            all_amps_true.append(np.array(amps_true))
            all_amps_mean.append(np.array(amps_mean))
            all_amps_std.append(np.array(amps_std))
        
            # Apply transformations in reverse order
            # Should we apply the transformation to mean and std as well?
            dummy_features = np.empty(1)
            for fn in self.transforms[::-1]:
                dummy_features, amps_pred = fn(dummy_features, all_amps_pred, rev=True)
                dummy_features, amps_true = fn(dummy_features, all_amps_true, rev=True)


        # here append to final vector of length # training points, N_samp and return
        prediction_amps = torch.tensor(np.stack(all_amps_pred, axis=1))
        true_amps = torch.tensor(np.stack(all_amps_true, axis=1))
        mean_amps = torch.tensor(np.stack(all_amps_mean, axis=1)) 
        sigma2_amps = torch.tensor(np.stack(all_amps_std, axis=1))

        # is it better / faster to rewrite it in a way to extract mean and std from the stacked pred in the end?
        return prediction_amps, true_amps, mean_amps, sigma2_amps

    def batch_statistics(self, x):
        """
        Calculating mean and standard deviation per batch
        """
        #TODO 
        # loop is in another function, only get mean and std
        self.reset_random() # straightforward way to get a different random sample from the bnn

        # get mean and std from prediction
        pred_batch, amp_batch = self.pred_batch(x)

        mu, logsigma2 = pred_batch[:,0], pred_batch[:,1]
        
        logsigma2 = logsigma2.clip(-20, 11)

        # calculate sigma_stoch, sigma_pred and sigma_tot
        sigma2 = np.exp(logsigma2)
        sigma_pred = np.sqrt(np.var(mu))
        sigma_tot = np.sqrt(sigma_pred**2 + sigma2)

        return pred_batch, amp_batch, mu, logsigma2
