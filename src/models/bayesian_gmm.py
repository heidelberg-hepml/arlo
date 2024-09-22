import math
import numpy as np
from torch import Tensor
import torch
import torch.nn as nn
from typing import Tuple, Optional

import networks as networks
from models.bayesian import Bayesian


class GaussianMixtureBNN(Bayesian):
    """
    BNN class specific for regression using a Gaussian mixture model (GMM).

    The interpretation of the BNN output is bound to the loss function (likelihood) chosen for training.
    If using a GMM, the first output of the BNN represents the mean values, the second output represents
    the logarithm of the Gaussian width and the third output represents the mixture weights (that sum to 1).
    Therefore, the GMM-BNN output is (3*num_mixtures)-dimensional (mus, sigma2s and alphas),
    where the PDF is given by: GMM = sum_i alphas[i]*Gauss(mus[i], sigma2s[i].sqrt())
    The number of mixture components is a free parameter (hyperparameter).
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

        We consider two call modes:
            1) training
            2) inference

        Args:
            x (Tensor): target values with
                1) shape=(batch_size, 1)
                2) shape=(batch_size, x_sample, 1)
            mus (Tensor): mean values with
                1) shape=(batch_size, num_mixtures)
                2) shape=(batch_size, 1, num_mixtures)
            log_sigma2s (Tensor): log sigma2 values with
                1) shape=(batch_size, num_mixtures)
                2) shape=(batch_size, 1, num_mixtures)
            alphas (Tensor): relative heights with
                1) shape=(batch_size, num_mixtures)
                2) shape=(batch_size, 1, num_mixtures)
                sum to 1.

        Returns:
            Tensor: log-likelihood with
                1) shape=(batch_size)
                2) shape=(batch_size, x_sample)
        """

        # calculate one-dimensional negative log-Gaussians
        # neg_log_gauss = -log(Gauss(mu_i, sigma_i))
        log_sigma2s = log_sigma2s.clamp(-20, 11)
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

    def neg_log_likelihood(self, x: Tensor, targets: Tensor):

        # compute output of BNN
        targets_reshaped = targets[:, None]
        outputs = self.normalized_net(x)  # feed data through network

        mus = outputs[:, 0 : self.num_mixtures]
        log_sigma2s = outputs[:, 1 * self.num_mixtures : 2 * self.num_mixtures]
        alphas = outputs[:, 2 * self.num_mixtures :]

        neg_log_likelihood = -self.log_likelihood(
            targets_reshaped, mus, log_sigma2s, alphas
        )
        return torch.mean(neg_log_likelihood)  # average over batch of data

    def batch_loss(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        take the input features and predict the amplitude
        """
        features, truth = self.get_inputs(x)
        loss_nll = self.neg_log_likelihood(features, truth)
        loss_kld = self.get_kl()
        loss = loss_nll + loss_kld / self.n_traindata

        d_result = {
            "kl": loss_kld.item(),
            "logl": loss_nll.item(),
        }
        return loss, d_result

    def normalized_net(self, x: Tensor) -> Tensor:
        y = self.net(x)  # feed topo-cluster features through network
        alphas = y[:, 2 * self.num_mixtures :]  # mixture weights
        alphas = nn.Softmax(dim=-1)(alphas)  # normalize mixture weights
        y = y[:, 0 * self.num_mixtures : 2 * self.num_mixtures]
        return torch.cat((y, alphas), axis=1)

    @torch.inference_mode()
    def predict_werrors(self, data_loader):
        all_amps_mean = []
        all_amps_modes = []
        all_amps_sigmas2 = []
        N_samp = self.params.get("n_sample", 1)
        print(N_samp)
        for _ in range(N_samp):  # Loop over samples
            self.reset_random()  # straightforward way to get a different random sample from the bnn
            mean_amps, mode_amps, sigmas2_amps, true_amps = self.batch_statistics(data_loader)

            all_amps_mean.append(mean_amps)
            all_amps_modes.append(mode_amps)
            all_amps_sigmas2.append(sigmas2_amps)

        preds = np.stack(all_amps_mean, axis=1)
        pred_modes = np.stack(all_amps_modes, axis=1)
        sigmas2_list = np.stack(all_amps_sigmas2, axis=1)

        if self.use_modes:
            return pred_modes, sigmas2_list, true_amps
        
        return preds, sigmas2_list, true_amps

    def batch_statistics(self, data_loader):
        """
        Calculating mean and standard deviation per batch
        """
        # only loop for data set, loop over samples in another function
        means = np.array([])
        modes = np.array([])
        amps_true = np.array([])
        sigmas2_list = np.array([])

        for batch_id, x in enumerate(data_loader):
            # calculate prediction similar to pred_batch function
            features, amp_batch = self.get_inputs(x)

            # self.enable_map()
            pred_batch = self.normalized_net(features)

            mus = pred_batch[:, 0 : self.num_mixtures]
            logsigma2s = pred_batch[:, 1 * self.num_mixtures : 2 * self.num_mixtures]
            sigma2s = logsigma2s.clamp(-20, 11).exp()
            alphas = pred_batch[:, 2 * self.num_mixtures :]

            mean_gmm = self.gmm_mean(alphas, mus)
            sigma2s_gmm = self.gmm_sigmas2(alphas, mus, sigma2s)
            mode_gmm = self.gmm_mode(alphas, mus, logsigma2s)

            amps_true = np.append(amps_true, amp_batch.detach().cpu().numpy())
            means = np.append(means, mean_gmm.detach().cpu().numpy())
            modes = np.append(modes, mode_gmm.detach().cpu().numpy())
            sigmas2_list = np.append(sigmas2_list, sigma2s_gmm.detach().cpu().numpy())

        # transform std
        dummy_features = np.empty(1)
        for fn in self.transforms[::-1]:
            # this gives access to original means before postprocessing
            dummy_features, sigmas2_list = fn(
                dummy_features, means, rev=True, is_sigma=True, sigmas2=sigmas2_list
            )
            dummy_features, means = fn(dummy_features, means, rev=True)
            dummy_features, amps_true = fn(dummy_features, amps_true, rev=True)
            dummy_features, modes = fn(dummy_features, modes, rev=True)

        return means, modes, sigmas2_list, amps_true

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
        x_min = 0.9 * torch.min(mus, dim=-1)[0].cpu().detach().numpy()
        x_max = 1.1 * torch.max(mus, dim=-1)[0].cpu().detach().numpy()

        # create array of ranges to check for maxima
        # create array of ranges to check for maxima
        x_test = torch.from_numpy(np.linspace(x_min, x_max, num=1000)).to(self.device)

        # reshape parameters for likelihood computations
        # x_test  : shape = (batch_size, x_sample, 1)
        # mus     : shape = (batch_size, 1, num_mixtures)
        # sigma2s : shape = (batch_size, 1, num_mixtures)
        # alphas  : shape = (batch_size, 1, num_mixtures)
        x_test_reshaped = torch.permute(x_test, dims=(1, 0))[:, :, None]
        mus_reshaped = mus[:, None, :]
        logsigma2s_reshaped = logsigma2s[:, None, :]
        alphas_reshaped = alphas[:, None, :]

        # compute negative log-likelihood (NLL)
        neg_log_likelihood = -self.log_likelihood(
            x_test_reshaped, mus_reshaped, logsigma2s_reshaped, alphas_reshaped
        )

        # choose x-point with largest likelihood value (= smallest NLL value)
        idxs = torch.argmin(neg_log_likelihood, dim=-1, keepdim=True)
        modes = torch.gather(torch.squeeze(x_test_reshaped, dim=-1), -1, idxs)

        # shape = (batch_size)
        predictions = torch.squeeze(modes, dim=-1)

        return predictions
