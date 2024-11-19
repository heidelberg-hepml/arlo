import numpy as np
import math
import torch
from torch import Tensor
import torch.nn as nn
from typing import Tuple

from models.repulsive import RepulsiveEnsemble
import networks as networks


class GaussianMixtureRepulsive(RepulsiveEnsemble):
    """
    Class which trains a repulsive ensemble
    """

    def __init__(self, params, device, doc):
        super().__init__(params, device, doc)

        self.num_mixtures = self.params.get("num_mixtures", 3)
        self.use_modes = self.params.get("use_modes", True)

    def log_likelihood(
        self,
        x: Tensor,
        mus: Tensor,
        log_sigma2s: Tensor,
        alphas: Tensor,
    ) -> Tensor:
        """
        Logarithm of the probability density of a Gaussian mixture distribution (log-likelihood).
        This construction uses the log-sum-exp method from PyTorch which is numerically
        more stable then just computing: log(prob) = log(sum_i alpha_i*Gauss(mu_i, sigma_i))

        Args:
            x (Tensor): target values with shape=(n_ensembles, batch_size, 1)
            mus (Tensor): mean values with shape=(n_ensembles, batch_size, num_mixtures)
            log_sigma2s (Tensor): log sigma2 values with shape=(n_ensembles, batch_size, num_mixtures)
            alphas (Tensor): relative heights with shape=(n_ensembles, batch_size, num_mixtures),
                are forced to sum to 1.

        Returns:
            Tensor: log-likelihood with shape=(n_ensembles, batch_size)
        """

        # calculate one-dimensional negative log-Gaussians
        # neg_log_gauss = -log(Gauss(mu_i, sigma_i))
        log_sigma2s = log_sigma2s.clamp(self.NBOUND, 11)
        neg_log_gauss = (mus - x) ** 2 / (
            2.0 * torch.exp(log_sigma2s)
        ) + 0.5 * log_sigma2s
        neg_log_gauss += 0.5 * np.log(2.0 * np.pi)  # constant

        # log_prob_components = -neg_log_gauss_i + log(alpha_i)
        #                     = log(Gauss(mu_i, sigma_i)) + log(alpha_i)
        log_likelihood_components = -neg_log_gauss + torch.log(alphas)

        # log_prob = log(sum_i exp(log_prob_components_i))
        #          = log(sum_i exp(log(Gauss(mu_i, sigma_i)) + log(alpha_i)))
        log_likelihood = torch.logsumexp(log_likelihood_components, dim=-1)

        return log_likelihood

    def neg_log_likelihood_and_kernel(
        self,
        x: Tensor,
        targets: Tensor,
    ) -> Tuple[Tensor, Tensor]:

        # compute output of BNN
        outputs = self.normalized_net(x)  # feed data through network

        mus = outputs[:, :, 0 : self.num_mixtures]
        log_sigma2s = outputs[:, :, 1 * self.num_mixtures : 2 * self.num_mixtures]
        alphas = outputs[:, :, 2 * self.num_mixtures :]

        neg_log_likelihood = -self.log_likelihood(targets, mus, log_sigma2s, alphas)

        k = self.kernel(neg_log_likelihood, neg_log_likelihood.detach(), sigma=self.h)
        kernel_loss = (
            self.beta / self.n_traindata * (k.sum(dim=1) / k.detach().sum(dim=1) - 1)
        )

        # average over batch_dim only
        mean_likelihood = torch.mean(neg_log_likelihood, dim=1)

        return mean_likelihood, kernel_loss

    def batch_loss(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)
        features, truth = self.add_channels(features, truth)

        # Get the individual losses
        loss_nll_ch, loss_kernel_ch = self.neg_log_likelihood_and_kernel(
            features, truth
        )
        loss_nll = torch.sum(loss_nll_ch, dim=0)
        loss_kernel = torch.sum(loss_kernel_ch, dim=0)
        loss_l2 = (
            1 / (2 * self.n_traindata * self.prior_width) * self.weight_norm(self.net)
        )

        # sum all up
        loss = loss_nll + loss_kernel + loss_l2

        d_result = {
            "l2_norm": loss_l2.item(),
            "logl": loss_nll.item(),
            "kernel": loss_kernel.item(),
        }
        return loss, d_result

    def normalized_net(self, x: Tensor) -> Tensor:
        y = self.net(x)
        alphas = y[:, :, 2 * self.num_mixtures :]  # mixture weights
        alphas = alphas.clamp(-20, 11)  # avoid NaNs and overflows in training.
        alphas = nn.Softmax(dim=-1)(alphas)  # normalize mixture weights
        y = y[:, :, 0 * self.num_mixtures : 2 * self.num_mixtures]
        return torch.cat((y, alphas), axis=2)

    @torch.inference_mode()
    def get_preds_sigmas(self, data_loader) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Calculating mean and standard deviation per batch
        """
        means = np.empty((0, self.channels))
        modes = np.empty((0, self.channels))
        amps_true = np.array([])
        sigmas2_list = np.empty((0, self.channels))

        for _, x in enumerate(data_loader):
            # calculate prediction similar to pred_batch function
            features, truth = self.get_inputs(x)
            features, truth_wch = self.add_channels(features, truth)

            # get network prediction
            pred = self.normalized_net(features)

            # Calculate means, modes and sigmas
            # shape = (n_chnnels, batch_size, num_mixtures)
            mus = pred[:, :, 0 : self.num_mixtures]
            logsigma2s = pred[:, :, 1 * self.num_mixtures : 2 * self.num_mixtures]
            sigma2s = logsigma2s.clamp(-20, 11).exp()
            alphas = pred[:, :, 2 * self.num_mixtures :]

            # shape = (n_chnnels, batch_size)
            mean_gmm = self.gmm_mean(alphas, mus)
            sigma2s_gmm = self.gmm_sigmas2(alphas, mus, sigma2s)
            mode_gmm = self.gmm_mode(alphas, mus, logsigma2s)

            amps_true = np.append(amps_true, truth.detach().cpu().numpy())
            means = np.append(means, mean_gmm.detach().cpu().numpy().T, axis=0)
            modes = np.append(modes, mode_gmm.detach().cpu().numpy().T, axis=0)
            sigmas2_list = np.append(
                sigmas2_list, sigma2s_gmm.detach().cpu().numpy().T, axis=0
            )

        if self.use_modes:
            print("shape of predictions: ", modes.shape)
            return modes, sigmas2_list, amps_true
        else:
            print("shape of predictions: ", means.shape)
            return means, sigmas2_list, amps_true

    def gmm_mean(self, alphas: Tensor, mus: Tensor) -> Tensor:
        # mean of Gaussian mixture distribution is given by
        # weighted mean of each individual distribution
        return torch.sum(alphas * mus, axis=-1)

    def gmm_sigmas2(self, alphas: Tensor, mus: Tensor, sigma2s: Tensor) -> Tensor:
        """
        Averaged variance or aleatoric uncertainty
        (should capture noise on labels and input data).
        """

        # variance of a mixture model (https://en.wikipedia.org/wiki/Mixture_distribution):
        # variance(mixture) = sum_i alpha_i*var_i + sum_i alpha_i*mu_i^2 + sum_i alpha_i*mu_i
        #                   = sum_i alpha_i*var_i + sum_i alpha_i*mu_i^2 + mean
        sigma_stoch2 = torch.sum(alphas * sigma2s, axis=-1)
        sigma_stoch2 += torch.sum(alphas * mus**2, axis=-1)
        sigma_stoch2 -= self.gmm_mean(alphas, mus) ** 2

        return sigma_stoch2

    def gmm_mode(self, alphas: Tensor, mus: Tensor, logsigma2s: Tensor) -> Tensor:

        # looks complicated but built-in torch does not allow that
        # select range to check for maxima
        x_min = 0.9 * torch.min(mus, dim=-1)[0]  # .cpu().detach().numpy()
        x_max = 1.1 * torch.max(mus, dim=-1)[0]  # .cpu().detach().numpy()
        x_min = torch.min(x_min, dim=0)[0].cpu().detach().numpy()
        x_max = torch.max(x_max, dim=0)[0].cpu().detach().numpy()

        # create array of ranges to check for maxima
        # x_test  : shape = (n_chnnels, x_sample, batch_size)
        x_test = torch.from_numpy(np.linspace(x_min, x_max, num=1000)).to(self.device)
        x_test = torch.stack(self.channels * [x_test])

        # reshape parameters for likelihood computations
        # x_test  : shape = (n_chnnels, batch_size, x_sample, 1)
        # mus     : shape = (n_chnnels, batch_size, 1, num_mixtures)
        # sigma2s : shape = (n_chnnels, batch_size, 1, num_mixtures)
        # alphas  : shape = (n_chnnels, batch_size, 1, num_mixtures)
        x_test_reshaped = torch.permute(x_test, dims=(0, 2, 1))[:, :, :, None]
        mus_reshaped = mus[:, :, None, :]
        logsigma2s_reshaped = logsigma2s[:, :, None, :]
        alphas_reshaped = alphas[:, :, None, :]

        # compute negative log-likelihood (NLL)
        neg_log_likelihood = -self.log_likelihood(
            x_test_reshaped, mus_reshaped, logsigma2s_reshaped, alphas_reshaped
        )

        # choose x-point with largest likelihood value (= smallest NLL value)
        idxs = torch.argmin(neg_log_likelihood, dim=-1, keepdim=True)
        modes = torch.gather(torch.squeeze(x_test_reshaped, dim=-1), -1, idxs)

        # shape = (n_chnnels, batch_size)
        predictions = torch.squeeze(modes, dim=-1)

        return predictions
