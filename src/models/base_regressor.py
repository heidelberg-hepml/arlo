import os
import time
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from datasets import *
from utils import *
from plotting import Plots

class BaseRegressor(nn.Module):
    """
    Base class to define a NN surrogate for regression

    #TODO: more comments here
    """
    def __init__(self, params, device, doc):
        """
        params: dictionary with all the parameters
        device: device
        doc: self-documenting class
        """
        super().__init__()
        self.params = params
        self.device = device
        self.doc = doc
        
        self.transforms = get_transformations(params.get('transforms', None), self.doc)
        self.bayesian = self.params.get('bayesian', False)
        self.repulsive = self.params.get('repulsive', False)
        self.batch_size = self.params.get('batch_size', 256)
        self.val_interval = self.params.get('val_interval', 10)

        self.net = self.define_model()
        print("init_model: architecture")
        print(self.net)
        param_count = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print(f'init model: Model has {param_count} parameters')
        self.params['parameter_count'] = param_count

    def define_model(self, ):
        pass

    def pred_batch(self, ):
        pass

    def prepare_training(self, ):
        self.train_loader, self.test_loader, self.val_loader = get_loaders(
                self.params.get('file_path'),
                self.params.get('split_fractions', [0.7,0.2,0.1]),
                self.params.get('batch_size', 256),
                self.transforms,
                self.device,
                shuffle=True,
                )

        self.use_scheduler = self.params.get('use_scheduler', False)
        self.train_losses = np.array([])
        self.train_losses_epoch = np.array([])
        self.val_losses = np.array([])
        self.val_losses_epoch = np.array([])

        self.n_trainbatches = len(self.train_loader)
        self.n_traindata = self.n_trainbatches*self.batch_size
        self.set_optimizer(steps_per_epoch=self.n_trainbatches)

        self.log = self.params.get('log', True)
        if self.log:
            log_dir = self.doc.basedir
            self.logger = SummaryWriter(log_dir)
            print(f"train_model: Logging to log_dir {log_dir}")
        else:
            print("train_model: log set to False. No logs will be written")
        


    def set_optimizer(self, steps_per_epoch=1, params=None):
        """ Initialize optimizer and learning rate scheduling """
        if params is None:
            params = self.params
        if self.repulsive:
            prior_width = self.params.get('prior_width', 1.)
            weight_decay = 1 / (2*self.n_traindata*prior_width**2)
        else:
            weight_decay = params.get("weight_decay", 0.)

        self.optimizer = torch.optim.AdamW(
                self.net.parameters(),
                lr = params.get("lr", 0.0002),
                betas = params.get("betas", [0.9, 0.999]),
                eps = params.get("eps", 1e-6),
                weight_decay = weight_decay
                )
        self.set_scheduler(self.optimizer, params, steps_per_epoch)

    def set_scheduler(self, optimizer, params, steps_per_epoch=1):
        lr_sched_mode = params.get("lr_scheduler", "reduce_on_plateau")

        if lr_sched_mode == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size = params["lr_decay_epochs"],
                gamma = params["lr_decay_factor"],
            )
        elif lr_sched_mode == "reduce_on_plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor = 0.8, patience = 50, cooldown = 100,
                threshold = 5e-5, threshold_mode = "rel", verbose=True
            )
        elif lr_sched_mode == "one_cycle_lr":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, params.get("max_lr", params["lr"]*10),
                epochs = params.get("cycle_epochs") or params["n_epochs"],
                steps_per_epoch=steps_per_epoch,
                pct_start=params.get("cycle_pct_start", 0.3)
            )
        elif lr_sched_mode == "cycle_lr":
            self.scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer, base_lr = params.get("lr", 1.0e-4),
                max_lr = params.get("max_lr", params["lr"]*10),
                step_size_up= params.get("step_size_up", 2000),
                mode = params.get("cycle_mode", "triangular"),
                cycle_momentum = False,
            )
        elif lr_sched_mode == "multi_step_lr":
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[2730, 8190, 13650, 27300], gamma=0.5
            )
        elif lr_sched_mode == "cosine_annealing":
            n_epochs = params.get("cycle_epochs") or params["n_epochs"]
            eta_min = params.get( "eta_min", 0)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs * steps_per_epoch, eta_min=eta_min
            )
        else:
            raise ValueError(f"scheduler f\"{lr_sched_mode}\" not recognised.")

    def run_training(self, ):
        self.prepare_training()
        n_epochs = self.params.get('n_epochs', 100)

        t_0 = time.time()
        for epoch in range(n_epochs):
            self.epoch = epoch
            self.net.train()
            self.train_one_epoch()
            if (self.epoch + 1) % self.val_interval == 0:
                self.eval()
                self.validate_one_epoch()
            if epoch==0:
                t1 = time.time()
                est = (t1-t_0)*n_epochs
                print(f'Training time estimate: {est/60:.2f} min = {est/60**2:.2f} h')
            sys.stdout.flush()
        t_1 = time.time()
        traintime = t_1 - t_0
        self.params['train_time'] = traintime
        print(
            f"train_model: Finished training {n_epochs} epochs after {traintime:.2f} s = {traintime / 60:.2f} min = {traintime / 60 ** 2:.2f} h.", flush=True)

        print("train_model: Saving final model: ", flush=True)
        self.save()
        # implement plotting
        if self.params.get('predict', True):
            print("predicting: Start prediction", flush=True)
            preds, amps = self.predict()
            print("saving true and predicted test amplitudes in pred_amps.npy")
            np.save(self.doc.basedir+'/pred_amps.npy', preds)
            np.save(self.doc.basedir+'/true_amps.npy', amps)

            self.plot_all(preds=preds, truth=amps) #TODO: only looking at test dl

    def train_one_epoch(self):
        # create list to save train_loss
        train_losses = np.array([])
        train_mean = []
        train_std = []
        N_amp = []


        # iterate batch wise over input
        for batch_id, x in enumerate(self.train_loader):

            self.optimizer.zero_grad()

            # calculate batch loss
            loss = self.batch_loss(x)

            # get number of samples, number of amplitudes, mean, std
            N_sample, N_amps, mean, std = self.batch_statistics(x)
            
            # Append batch means and stds to the list
            train_mean.append(mean.detach().cpu().numpy())
            train_std.append(std.detach().cpu().numpy())
            N_amp.append(N_amps)

            if np.isfinite(loss.item()):
                loss.backward()
                self.optimizer.step()
                train_losses = np.append(train_losses, loss.item())

                if self.use_scheduler:
                    self.scheduler.step()
            else:
                print(f"train_model: Unstable loss. Skipped backprop for epoch {self.epoch}, batch_id {batch_id}")

        self.train_losses_epoch = np.append(self.train_losses_epoch, train_losses.mean())
        self.train_losses = np.concatenate([self.train_losses, train_losses], axis=0)
        if self.log:
            self.logger.add_scalar("train_losses_epoch", self.train_losses_epoch[-1], self.epoch)
            if self.use_scheduler:
                self.logger.add_scalar("learning_rate_epoch", self.scheduler.get_last_lr()[0],
                                       self.epoch)
        
        train_mean = np.concatenate(train_mean, axis=1)
        train_std = np.concatenate(train_std, axis=1)
        N_amp = np.sum(N_amp)
        print("N_amps: ", N_amp)
        print("N_samp: ", N_sample)
        print("mean: ", train_mean)
        print("std: ", train_std)

        

    @torch.inference_mode()
    def validate_one_epoch(self):

        val_losses = np.array([])
        # iterate batch wise over input
        for batch_id, x in enumerate(self.val_loader):

            # calculate batch loss
            loss = self.batch_loss(x)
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

        dummy_features = np.empty(1)
        for fn in self.transforms[::-1]:
            dummy_features, amps_pred = fn(dummy_features, amps_pred, rev=True)
            dummy_features, amps_true = fn(dummy_features, amps_true, rev=True)
        return amps_pred, amps_true


    def plot_all(self, preds, truth):
        plots = Plots(preds, truth, self.doc, self.params)
        plots.plot_amplitudes(preds, truth)

    def save(self, epoch=""):
        """ Save the model, and more if needed"""
        torch.save({#"opt": self.optim.state_dict(),
                    "net": self.net.state_dict(),
                    #"losses": self.losses_test,
                    #"learning_rates": self.learning_rates,
                    }#"epoch": self.epoch}
                    , self.doc.get_file(f"model{epoch}.pt"))

    def load(self, epoch=""):
        """ Load the model, and more if needed"""
        name = self.doc.get_file(f"model{epoch}.pt")
        state_dicts = torch.load(name, map_location=self.device)
        self.net.load_state_dict(state_dicts["net"])

        #self.losses_test = state_dicts.get("losses", {})
        #self.learning_rates = state_dicts.get("learning_rates", [])
        #self.epoch = state_dicts.get("epoch", 0)
        #self.optim.load_state_dict(state_dicts["opt"])
        self.net.to(self.device)
