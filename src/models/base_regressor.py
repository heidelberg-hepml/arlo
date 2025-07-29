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
        self.NBOUND = -30 if torch.get_default_dtype() == torch.float64 else -20
        print("INFO: Bound for numerical stability set to:  ", self.NBOUND)

        self.transforms = get_transformations(params.get("transforms", None), self.doc)
        self.bayesian = self.params.get("bayesian", False)
        self.repulsive = self.params.get("repulsive", False)
        self.batch_size = self.params.get("batch_size", 256)
        self.val_interval = self.params.get("val_interval", 10)
        self.post_calibration = self.params.get("post_calibration", False)

        self.net = self.define_model()
        if self.params.get("dtype") == "float64":
            self.net = self.net.to(torch.float64)
        print("init_model: architecture")
        print(self.net)
        param_count = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print(f"init model: Model has {param_count} parameters")
        self.params["parameter_count"] = param_count
        N_samp = self.params.get("n_sample", 1)
        N_samp_train = self.params.get("n_sample_train", 1)

    def define_model(self,):
        pass

    def prepare_training(self,):
        self.train_loader, self.test_loader, self.val_loader, self.train_nos_loader = get_loaders(
            self.params.get("file_path"),
            self.params.get("split_fractions", [0.7, 0.2, 0.1]),
            self.params.get("batch_size", 256),
            self.transforms,
            self.device,
            shuffle=True,
        )

        self.use_scheduler = self.params.get("use_scheduler", False)
        self.train_losses = np.array([])
        self.train_losses_epoch = np.array([])
        self.val_losses = np.array([])
        self.val_losses_epoch = np.array([])

        self.n_trainbatches = len(self.train_loader)
        self.n_traindata = self.n_trainbatches * self.batch_size
        self.set_optimizer(steps_per_epoch=self.n_trainbatches)

        self.log = self.params.get("log", True)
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
        weight_decay = params.get("weight_decay", 0.0)

        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=params.get("lr", 0.0002),
            betas=params.get("betas", [0.9, 0.999]),
            eps=params.get("eps", 1e-6),
            weight_decay=weight_decay,
        )
        self.set_scheduler(self.optimizer, params, steps_per_epoch)

    def set_scheduler(self, optimizer, params, steps_per_epoch=1):
        lr_sched_mode = params.get("lr_scheduler", "reduce_on_plateau")

        if lr_sched_mode == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=params["lr_decay_epochs"], gamma=params["lr_decay_factor"],
            )
        elif lr_sched_mode == "reduce_on_plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=0.8, patience=50, cooldown=100, threshold=5e-5, threshold_mode="rel", verbose=True
            )
        elif lr_sched_mode == "one_cycle_lr":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                params.get("max_lr", params["lr"] * 10),
                epochs=params.get("cycle_epochs") or params["n_epochs"],
                steps_per_epoch=steps_per_epoch,
                pct_start=params.get("cycle_pct_start", 0.3),
            )
        elif lr_sched_mode == "cycle_lr":
            self.scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer,
                base_lr=params.get("lr", 1.0e-4),
                max_lr=params.get("max_lr", params["lr"] * 10),
                step_size_up=params.get("step_size_up", 2000),
                mode=params.get("cycle_mode", "triangular"),
                cycle_momentum=False,
            )
        elif lr_sched_mode == "multi_step_lr":
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[2730, 8190, 13650, 27300], gamma=0.5
            )
        elif lr_sched_mode == "cosine_annealing":
            n_epochs = params.get("cycle_epochs") or params["n_epochs"]
            eta_min = params.get("eta_min", 0)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs * steps_per_epoch, eta_min=eta_min
            )
        else:
            raise ValueError(f'scheduler f"{lr_sched_mode}" not recognised.')

    def run_training(self,):
        self.prepare_training()
        n_epochs = self.params.get("n_epochs", 100)

        best_val_loss = 1e8
        best_epoch = None
        t_0 = time.time()
        for epoch in range(n_epochs):
            self.epoch = epoch
            self.net.train()
            self.train_one_epoch()
            if (self.epoch + 1) % self.val_interval == 0:
                self.eval()
                val_loss = self.validate_one_epoch()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save(epoch="_best")
                    best_epoch = epoch
            if epoch == 0:
                t1 = time.time()
                est = (t1 - t_0) * n_epochs
                print(f"Training time estimate: {est/60:.2f} min = {est/60**2:.2f} h")
            sys.stdout.flush()
        t_1 = time.time()
        traintime = t_1 - t_0
        self.params["train_time"] = traintime
        self.params["best_epoch"] = best_epoch
        print(
            f"train_model: Finished training {n_epochs} epochs after {traintime:.2f} s = {traintime / 60:.2f} min = {traintime / 60 ** 2:.2f} h.",
            flush=True,
        )

        print("train_model: Saving final model: ", flush=True)
        self.save()
        print(
            "Best epoch is: ", best_epoch,
        )
        # predict and plotting
        # load 'best' model
        self.load(epoch="_best")
        if self.params.get("predict", True):
            print("predicting: Start prediction", flush=True)
            # TODO switch between pred types using a param?
            preds_test, sigma2s_syst_test, sigmas2_stat_test, sigmas2_tot_test, amps_test = self.predict_werrors(
                self.test_loader
            )
            print("preds_test: ", preds_test.shape)
            self.statistics()
            # self.cut_data(preds_test, sigma2s_test, amps_test)

            print("predicting: start prediction for the training dataset")
            preds_train, sigma2s_syst_train, sigmas2_stat_train, sigmas2_tot_train, amps_train = self.predict_werrors(
                self.train_nos_loader
            )

            print("preds_train: ", preds_train.shape)
            self.statistics()

            if self.post_calibration:
                preds_test_cal, amps_test_cal, sigma2s_stoch_test_cal, stat_test_cal, tot_test_cal = model.calibrate()
                plots_test_cal = Plots(
                    preds_test_cal,
                    amps_test_cal,
                    sigma2s_stoch_test_cal,
                    stat_test_cal,
                    tot_test_cal,
                    doc,
                    params,
                    label="calibrated",
                )
                model.save_preds(
                    preds_test_cal,
                    amps_test_cal,
                    sigma2s_stoch_test_cal,
                    stat_test_cal,
                    tot_test_cal,
                    label="calibrated",
                )
                plots_test_cal.plot_amplitudes()

            self.plot_all()

    def train_one_epoch(self):
        pass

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
        return self.val_losses_epoch[-1]

    def statistics(self, label="test"):
        preds, amps, sigma2s_syst, sigma2s_stat, sigma2s_tot = self.get_stored_preds(label)
        print("preds list shape: ", preds.shape)
        print("sigmas list shape: ", sigma2s_syst.shape)
        print("amps list shape: ", amps.shape)

        sigma_syst = np.sqrt(sigma2s_syst)
        sigma_stat = np.sqrt(sigma2s_stat)
        sigma_tot = np.sqrt(sigma2s_tot)

        print("median sig syst: ", np.median(sigma_syst))
        print("median sig stat: ", np.median(sigma_stat))
        print("median sig tot: ", np.median(sigma_tot))
        print("median preds: ", np.median(preds))
        print("relative uncertainties: ")
        print("median sig syst / amps: ", np.median(sigma_syst / preds))
        print("median sig stat / amps: ", np.median(sigma_stat / preds))
        print("median sig tot / amps: ", np.median(sigma_tot / preds))

    @torch.inference_mode()
    def predict(self,):
        # TODO: Only the test dataset or everything?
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

    @torch.inference_mode()
    def predict_werrors(self, data_loader):
        mean_amps, sigmas2_stoch, true_amps = self.get_preds_sigmas(data_loader)

        # save all preds and unc before postprocessing
        self.save_preds(mean_amps, true_amps, sigmas2_stoch, label=f"all_raw_{data_loader.dataset.split}")

        # Get mean and std of the ensemble
        sigmas2_stoch = sigmas2_stoch.mean(-1)  # shape (data, )
        sigmas2_stat = np.var(mean_amps, -1)
        sigmas2_tot = sigmas2_stoch + sigmas2_stat if not self.params.get("no_stoch", False) else sigmas2_stat
        mean_amps = mean_amps.mean(-1)

        nll_syst = np.mean(0.5 * (np.log(sigmas2_stoch) + (mean_amps - true_amps) ** 2 / sigmas2_stoch))
        nll_tot = np.mean(0.5 * (np.log(sigmas2_tot) + (mean_amps - true_amps) ** 2 / sigmas2_tot))
        print("mean NLL before postprocessing w/ syst: ", nll_syst)
        print("mean NLL before postprocessing w/ syst+stat: ", nll_tot)

        # save mean preds and unc before postprocessing
        self.save_preds(
            mean_amps,
            true_amps,
            sigmas2_stoch,
            sigmas2_stat,
            sigmas2_tot,
            label=f"mean_raw_{data_loader.dataset.split}",
        )

        dummy_features = np.empty(1)
        for fn in self.transforms[::-1]:
            # this gives access to original means before postprocessing
            dummy_features, sigmas2_stoch = fn(
                dummy_features, mean_amps, rev=True, is_sigma=True, sigmas2=sigmas2_stoch
            )
            dummy_features, sigmas2_stat = fn(dummy_features, mean_amps, rev=True, is_sigma=True, sigmas2=sigmas2_stat)
            dummy_features, sigmas2_tot = fn(dummy_features, mean_amps, rev=True, is_sigma=True, sigmas2=sigmas2_tot)

            dummy_features, mean_amps = fn(dummy_features, mean_amps, rev=True)
            dummy_features, true_amps = fn(dummy_features, true_amps, rev=True)

        print("shape after postprocessing: ", mean_amps.shape, sigmas2_stoch.shape)
        if self.params.get("no_stoch", False):
            print("model was trained without heteroscedastic loss, setting sigma_syst to zero")
            sigmas2_stoch *= 0.0
        # save final predictions in amplitudes space
        self.save_preds(
            mean_amps, true_amps, sigmas2_stoch, sigmas2_stat, sigmas2_tot, label=data_loader.dataset.split, store=True
        )
        return mean_amps, sigmas2_stoch, sigmas2_stat, sigmas2_tot, true_amps

    def calibrate(self,):
        """ Calibrate systematic uncertainties after getting the mean predictions"""
        preds_train, amps_train, syst_train, stat_train, tot_train = self.get_stored_preds("train")
        preds_test, amps_test, syst_test, stat_test, tot_test = self.get_stored_preds("test")

        preds_train, preds_val = torch.chunk(torch.tensor(preds_train), 2)
        amps_train, amps_val = torch.chunk(torch.tensor(amps_train), 2)
        syst_train, syst_val = torch.chunk(torch.tensor(syst_train), 2)

        logT2 = torch.nn.Parameter(torch.zeros(1))
        cal_optim = torch.optim.SGD([logT2], lr=self.params.get("T_lr", 1.0e-6))

        n_its = self.params.get("T_iters", 1000)
        best_val = 42
        best_logT2 = 0
        for n in range(n_its):
            reco = (preds_train - amps_train) ** 2
            logsigma2_cal = torch.log(syst_train) + logT2

            loss = (0.5 * (reco / torch.exp(logsigma2_cal) + logsigma2_cal)).mean()
            loss.backward()
            cal_optim.step()
            with torch.no_grad():
                val_reco = (preds_val - amps_val) ** 2
                logsigma2_cal_val = torch.log(syst_val) + logT2
                val_loss = (0.5 * (val_reco / torch.exp(logsigma2_cal_val) + logsigma2_cal_val)).mean()
                if val_loss < best_val:
                    best_val = val_loss
                    best_logT2 = torch.clone(logT2)

        print("INFO: best validation loss: ", best_val)
        print("INFO: best logT2: ", logT2)
        print("INFO: best T: ", torch.exp(best_logT2 / 2))

        return preds_test, amps_test, syst_test * np.exp(best_logT2.detach().numpy()), stat_test, tot_test

    @torch.inference_mode()
    def get_preds_sigmas(self, data_loader):
        pass

    def plot_all(self,):
        preds_list, amps_list, sigma2s_syst, sigma2s_stat, sigma2s_tot = self.get_stored_preds("train")
        plots_train = Plots(
            preds_list, amps_list, sigma2s_syst, sigma2s_stat, sigma2s_tot, self.doc, self.params, label="train"
        )
        plots_train.plot_amplitudes()

        preds_list, amps_list, sigma2s_syst, sigma2s_stat, sigma2s_tot = self.get_stored_preds("test")
        plots_test = Plots(
            preds_list, amps_list, sigma2s_syst, sigma2s_stat, sigma2s_tot, self.doc, self.params, label="test"
        )
        plots_test.plot_amplitudes()

    def save_preds(self, preds, true, sigmas_syst, sigmas_stat=None, sigmas_tot=None, label="test", store=False):
        """
        Save predictions in a numpy file
        """
        np.save(self.doc.basedir + f"/pred_{label}.npy", preds)
        np.save(self.doc.basedir + f"/amps_{label}.npy", true)
        np.save(self.doc.basedir + f"/sigma2s_{label}.npy", sigmas_syst)
        if sigmas_stat is not None:
            np.save(self.doc.basedir + f"/sigma2s_stat_{label}.npy", sigmas_stat)
        if sigmas_tot is not None:
            np.save(self.doc.basedir + f"/sigma2s_tot_{label}.npy", sigmas_tot)

        if store and label == "train":
            self.pred_train = preds
            self.true_train = true
            self.sigmas2_stoch_train = sigmas_syst
            self.sigmas2_stat_train = sigmas_stat
            self.sigmas2_tot_train = sigmas_tot
        elif store and label == "test":
            self.pred_test = preds
            self.true_test = true
            self.sigmas2_stoch_test = sigmas_syst
            self.sigmas2_stat_test = sigmas_stat
            self.sigmas2_tot_test = sigmas_tot

    def load_preds(self, label="test"):
        """
        Load saved predictions
        """
        preds = np.load(self.doc.basedir + f"/pred_{label}.npy")
        true = np.load(self.doc.basedir + f"/amps_{label}.npy")
        sigmas_syst = np.load(self.doc.basedir + f"/sigma2s_{label}.npy")
        sigmas_stat = np.load(self.doc.basedir + f"/sigma2s_stat_{label}.npy")
        sigmas_tot = np.load(self.doc.basedir + f"/sigma2s_tot_{label}.npy")

        if label == "train":
            self.pred_train = preds
            self.true_train = true
            self.sigmas2_stoch_train = sigmas_syst
            self.sigmas2_stat_train = sigmas_stat
            self.sigmas2_tot_train = sigmas_tot
        elif label == "test":
            self.pred_test = preds
            self.true_test = true
            self.sigmas2_stoch_test = sigmas_syst
            self.sigmas2_stat_test = sigmas_stat
            self.sigmas2_tot_test = sigmas_tot

    def get_stored_preds(self, label="test"):
        if label == "test":
            return (
                self.pred_test,
                self.true_test,
                self.sigmas2_stoch_test,
                self.sigmas2_stat_test,
                self.sigmas2_tot_test,
            )
        if label == "train":
            return (
                self.pred_train,
                self.true_train,
                self.sigmas2_stoch_train,
                self.sigmas2_stat_train,
                self.sigmas2_tot_train,
            )

    def save(self, epoch=""):
        """ Save the model, and more if needed"""
        torch.save(
            {  # "opt": self.optim.state_dict(),
                "net": self.net.state_dict(),
                # "losses": self.losses_test,
                # "learning_rates": self.learning_rates,
            },  # "epoch": self.epoch}
            self.doc.get_file(f"model{epoch}.pt"),
        )

    def load(self, epoch=""):
        """ Load the model, and more if needed"""
        name = self.doc.get_file(f"model{epoch}.pt")
        state_dicts = torch.load(name, map_location=self.device)
        self.net.load_state_dict(state_dicts["net"])

        # self.losses_test = state_dicts.get("losses", {})
        # self.learning_rates = state_dicts.get("learning_rates", [])
        # self.epoch = state_dicts.get("epoch", 0)
        # self.optim.load_state_dict(state_dicts["opt"])
        self.net.to(self.device)

    def cut_data(
        self, preds_list, sigma2s_list, amps_list,
    ):
        amps = amps_list
        preds = np.mean(preds_list, axis=1)
        sigma2s = np.mean(sigma2s_list, axis=1)
        preds_sorted = np.sort(preds)
        idx_sorted = np.argsort(preds)

        amps_sorted = amps[idx_sorted]
        sigma2s_sorted = sigma2s[idx_sorted]
        preds_list_sorted = preds_list[idx_sorted]

        # Define the percentage to cut
        cut_off = self.params.get("cut_off", 100)
        cutoff_index = int(len(preds_sorted) * (cut_off / 100))

        # Slice the array to get the desired portion
        preds_cut = preds_sorted[:cutoff_index]
        sigma2s_cut = sigma2s_sorted[:cutoff_index]
        amps_cut = amps_sorted[:cutoff_index]
        preds_list_cut = preds_list_sorted[:cutoff_index]

        sigma_stat = np.std(preds_list_cut, axis=1)
        sigma_syst = np.sqrt(sigma2s_cut)
        sigma_tot = np.sqrt(sigma_stat ** 2 + sigma_syst ** 2)

        print("cut-off values with a cut-off after", cut_off, "%.")
        print(len(preds_cut))
        print("mean sig syst: ", np.mean(sigma_syst))
        print("mean sig stat: ", np.mean(sigma_stat))
        print("mean sig tot: ", np.mean(sigma_tot))
        print("mean preds: ", np.mean(preds_cut))
        print("relative uncertainties: ")
        print("mean sig syst / amps: ", np.mean(sigma_syst / preds_cut))
        print("mean sig stat / amps: ", np.mean(sigma_stat / preds_cut))
        print("mean sig tot / amps: ", np.mean(sigma_tot / preds_cut))
