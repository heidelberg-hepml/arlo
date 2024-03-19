import os
import time
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

class BaseRegressor(nn.Module):
    """
    Base class to define a NN surrogate for regression

    more comments here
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

        self.net = self.define_model()
        param_count = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print(f'init model: Model has {param_count} parameters')
        self.params['parameter_count'] = param_count

    def define_model(self, ):
        pass

    def eval_batch(self, ):
        pass

    def prepare_training(self, ):
        raise NotImplementedError

    def run_training(self, ):
        raise NotImplementedError

    #still buggy
    def train_one_epoch(self):
        # create list to save train_loss
        train_losses = np.array([])

        # iterate batch wise over input
        for batch_id, x in enumerate(self.train_loader):

            self.optimizer.zero_grad()

            # calculate batch loss
            loss = self.batch_loss(x)

            if np.isfinite(loss.item()): # and (abs(loss.item() - loss_m) / loss_s < 5 or len(self.train_losses_epoch) == 0):
                loss.backward()
                self.optimizer.step()
                train_losses = np.append(train_losses, loss.item())
                # if self.log:
                #     self.logger.add_scalar("train_losses", train_losses[-1], self.epoch*self.n_trainbatches + batch_id)

                if self.use_scheduler:
                    self.scheduler.step()
                    # if self.log:
                    #     self.logger.add_scalar("learning_rate", self.scheduler.get_last_lr()[0],
                    #                            self.epoch * self.n_trainbatches + batch_id)

            else:
                print(f"train_model: Unstable loss. Skipped backprop for epoch {self.epoch}, batch_id {batch_id}")

        self.train_losses_epoch = np.append(self.train_losses_epoch, train_losses.mean())
        self.train_losses = np.concatenate([self.train_losses, train_losses], axis=0)
        if self.log:
            self.logger.add_scalar("train_losses_epoch", self.train_losses_epoch[-1], self.epoch)
            if self.use_scheduler:
                self.logger.add_scalar("learning_rate_epoch", self.scheduler.get_last_lr()[0],
                                       self.epoch)

    #still buggy
    @torch.inference_mode()
    def validate_one_epoch(self):
        
        val_losses = np.array([])
        # iterate batch wise over input
        for batch_id, x in enumerate(self.val_loader):

            # calculate batch loss
            loss = self.batch_loss(x)
            val_losses = np.append(val_losses, loss.item())
            # if self.log:
            #     self.logger.add_scalar("val_losses", val_losses[-1], self.epoch*self.n_trainbatches + batch_id)

        self.val_losses_epoch = np.append(self.val_losses_epoch, val_losses.mean())
        self.val_losses = np.concatenate([self.val_losses, val_losses], axis=0)
        if self.log:
            self.logger.add_scalar("val_losses_epoch", self.val_losses_epoch[-1], self.epoch)


    def plot_all(self, ):
        raise NotImplementedError

