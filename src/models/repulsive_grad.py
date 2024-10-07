import numpy as np
import math
import torch
import torch.nn as nn
import torch.autograd as autograd
import torch.tensor as Tensor
from typing import Callable, List, Tuple, Optional
from abc import abstractmethod

from models.base_regressor import BaseRegressor
import networks as networks

class FuncRepulsiveEnsemble(BaseRegressor):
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

        self.shapes = []
        self.edges = [0, ]
        #try:
        nnet = getattr(networks, net)(self.params).to(self.device)
        init_weights = [] #torch.empty((self.channels, 0)).to(self.device)
        for param in nnet.parameters():
            self.shapes.append(param.shape[1:])
            self.edges.append(self.edges[-1] + param.shape[1:].numel())
            init_weights.append(param.reshape(self.channels, -1)) #)torch.cat((init_weights, param.reshape(self.channels, -1)), dim=1)
        init_weights = torch.cat(init_weights, dim=1)
        self._weights = init_weights.detach().requires_grad_(True)
        print(f"INFO: The shapes of the network are: ", self.shapes)
        print(f"INFO: The edges of the network are: ", self.edges)
        self.ssge = SpectralSteinEstimator(0.0095, None, device=self.device)
        return nnet
        #except AttributeError:
        #    raise NotImplementedError(f"build_model: Network class {net} not recognised")
     
    @torch.no_grad()
    def validate_one_epoch(self):
        val_losses = np.array([])
        val_logl = np.array([])
        # iterate batch wise over input
        for batch_id, x in enumerate(self.val_loader):

            # calculate batch loss
            features, truth = self.get_inputs(x)
            features, truth = self.add_channels(features, truth)

            pred = self.net(features, self._weights, self.edges, self.shapes)
            if self.params.get('no_stoch', False):
                mu = pred[:,:,0]
                logsigma2 = torch.ones_like(mu)
            else:
                mu, logsigma2 = pred[:,:,0], pred[:,:,1]

            reco = (mu - truth.squeeze())**2
            amp_loss = 0.5*(reco/logsigma2.exp() + logsigma2) + 0.5 * np.log(2.0 * np.pi) # constant
        
            # score gradients
            amp_mean, amp_std = amp_loss.mean(dim=1), amp_loss.std(dim=1)
            log_prob = amp_mean.sum()

            val_losses = np.append(val_losses, log_prob.item())
            val_logl = np.append(val_logl, amp_loss.mean().item())

        self.val_losses_epoch = np.append(self.val_losses_epoch, val_losses.mean())
        self.val_losses = np.concatenate([self.val_losses, val_losses], axis=0)
        if self.log:
            self.logger.add_scalar("val_losses_epoch", self.val_losses_epoch[-1], self.epoch)
            self.logger.add_scalar("val_logl", val_logl.mean(), self.epoch)
        return self.val_losses_epoch[-1]
    
    def train_one_epoch(self):
        # create list to save train_loss
        train_losses = np.array([])
        
        # iterate batch wise over input
        for batch_id, x in enumerate(self.train_loader):
            #print('AAA wegihtsdsd:')
            #print(self._weights[:,0])
            weights = self.get_weights(get_state=True)
            #self.set_weights(self._weights)

            self.optimizer.zero_grad()

            # calculate batch loss
            update, d_results = self.batch_loss(x, weights)

            #if np.isfinite(update.item()):
            weights.grad = -update
            self.optimizer.step()
                #train_losses = np.append(train_losses, loss.item())

            if self.use_scheduler:
                self.scheduler.step()
            #else:
            #    print(f"train_model: Unstable loss. Skipped backprop for epoch {self.epoch}, batch_id {batch_id}")
            
            if self.log:
                #self.logger.add_scalar("train_losses", loss.item(), 
                #                       batch_id + len(self.train_losses_epoch)*self.n_trainbatches)
                for key, val in d_results.items():
                    self.logger.add_scalar(key, val, 
                                        batch_id + len(self.train_losses_epoch)*self.n_trainbatches)

        #self.train_losses_epoch = np.append(self.train_losses_epoch, train_losses.mean())
        #self.train_losses = np.concatenate([self.train_losses, train_losses], axis=0)
        #if self.log:
        #    self.logger.add_scalar("train_losses_epoch", self.train_losses_epoch[-1], self.epoch)
        #    if self.use_scheduler:
        #        self.logger.add_scalar("learning_rate_epoch", self.scheduler.get_last_lr()[0],
        #                               self.epoch)
    
    def sample_normal_weights(self, ):
        wgt = self.get_weights()
        sampled_weights = torch.randn_like(wgt)*1e-0
        return sampled_weights

    def get_weights(self, get_state=False):
        if get_state:
            return self._weights
        else:
            weights = torch.empty(self.channels,0).to(self._weights.device).requires_grad_(True)
            for param in self.net.parameters():
                weights = torch.cat((weights, param.reshape(self.channels, -1)), dim=1)
            return weights

    @torch.no_grad()
    def set_weights(self, input_w, save_state=False):
        for n, param in enumerate(self.net.parameters()):
            left, right = self.edges[n], self.edges[n+1]
            if len(self.shapes[n]) == 2:
                param = torch.clone(input_w[:,left:right].reshape(-1, self.shapes[n][0], self.shapes[n][1]))
            else:
                param = torch.clone(input_w[:,left:right].reshape(-1, self.shapes[n][0]))
        if save_state:
            self._weights = input_w

    def batch_loss(self, x, weights):
        """
        take the input features and predict the amplitude
        """
        #get weights from the network
        weights = weights.detach().requires_grad_(True)
        #self.set_weights(weights, save_state=True)
        
        features, truth = self.get_inputs(x)
        features, truth = self.add_channels(features, truth)

        pred = self.net(features, weights, self.edges, self.shapes)
        if self.params.get('no_stoch', False):
            mu = pred[:,:,0]
            logsigma2 = torch.ones_like(mu)
        else:
            mu, logsigma2 = pred[:,:,0], pred[:,:,1]

        reco = (mu - truth.squeeze())**2
        amp_loss = 0.5*(reco/logsigma2.exp() + logsigma2) + 0.5 * np.log(2.0 * np.pi) # constant
        
        # score gradients
        amp_mean, amp_std = amp_loss.mean(dim=1), amp_loss.std(dim=1)
        log_prob = amp_mean.mean()
        score_grad = autograd.grad(log_prob, amp_loss, retain_graph=True)[0]
        
        # functional prior
        weights_prior = self.sample_normal_weights()
        #self.set_weights(w_prior)
        prior_pred = self.net(features, weights_prior, self.edges, self.shapes)
        mu_prior, logsigma2_prior = prior_pred[:,:,0], prior_pred[:,:,1]
        amp_prior = 0.5*((mu_prior - truth.squeeze())**2/logsigma2_prior.exp() + logsigma2_prior + np.log(2.0*np.pi))
        prior_grad = self.ssge.compute_score_gradients(amp_loss, amp_prior)
        
        
        #repulsive term
        k = self.kernel(amp_loss, amp_loss.detach())
        grad_k = -autograd.grad(k.sum(), amp_loss)[0]
        grad_k = grad_k.view(amp_loss.shape[0], -1)
        grad_density = grad_k/k.sum(dim=1, keepdim=True)
        
        # get update
        driv = score_grad + prior_grad
        grad_update = (- driv + grad_density/self.n_traindata)*self.scheduler.get_last_lr()[0]
        #print('AAAA grads: ')
        #print(score_grad, prior_grad, grad_density)
        w_update = autograd.grad(amp_loss, weights, grad_outputs=grad_update, retain_graph=False)[0]
        
        #print(w_update)
        d_result = {'reco': reco.mean().item(), 'logsigma2': logsigma2.mean().item(),
                    'logl': amp_loss.mean().item(), } #'l2_norm': loss_w.item()}
        return w_update, d_result

    def get_inputs(self, x):#TODO: add weights if needed
        features = x[0]
        amplitude = x[1]
        return features, amplitude

#    @torch.inference_mode()
    @torch.no_grad()
    def pred_batch(self, x):
        features, amps = self.get_inputs(x)
        features, _ = self.add_channels(features, amps)
        
        pred = self.net(features)
        
        # approx map output
        pred = pred[:,:,0].mean(dim=0)
        return pred.cpu().numpy(), amps.cpu().numpy()

#    @torch.inference_mode()
    @torch.no_grad()
    def get_preds_sigmas(self, data_loader):
        mean = np.empty((0, self.channels))
        amps_true = np.array([])
        sigmas2_list = np.empty((0, self.channels))
        for batch_id, x in enumerate(data_loader):
            features, truth = self.get_inputs(x)
            features, truth_wch = self.add_channels(features, truth)

            pred = self.net(features, self._weights, self.edges, self.shapes)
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
        return mean, sigmas2_list, amps_true
    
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

class BaseScoreEstimator:

    @staticmethod
    def rbf_kernel(x1: Tensor,
                   x2: Tensor,
                   sigma: float) -> Tensor:
        return torch.exp(-((x1 - x2).pow(2).sum(-1))/(2 * sigma ** 2))

    def gram_matrix(self,
             x1: Tensor,
             x2: Tensor,
             sigma: float) -> Tensor:
        x1 = x1.unsqueeze(-2) # Make it into a column tensor
        x2 = x2.unsqueeze(-3) # Make it into a row tensor
        return self.rbf_kernel(x1, x2, sigma)

    def grad_gram(self,
                  x1: Tensor,
                  x2: Tensor,
                  sigma: float) -> Tensor:
        """
        Computes the gradients of the RBF gram matrix with respect
        to the inputs x1 an x2. It is given by
        .. math::
            \nabla_x1 k(x1, x2) = k(x1, x2) \frac{x1- x2}{\sigma^2}

            \nabla_x2 k(x1, x2) = k(x1, x2) -\frac{x1- x2}{\sigma^2}

        :param x1: (Tensor) [N x D]
        :param x2: (Tensor) [M x D]
        :param sigma: (Float) Width of the RBF kernel
        :return: Gram matrix [N x M],
                 gradients with respect to x1 [N x M x D],
                 gradients with respect to x2 [N x M x D]

        """
        with torch.no_grad():
            Kxx = self.gram_matrix(x1, x2, sigma)

            x1 = x1.unsqueeze(-2)  # Make it into a column tensor
            x2 = x2.unsqueeze(-3)  # Make it into a row tensor
            diff = (x1 - x2) / (sigma ** 2)

            dKxx_dx1 = Kxx.unsqueeze(-1) * (-diff)
            dKxx_dx2 = Kxx.unsqueeze(-1) * diff
            return Kxx, dKxx_dx1, dKxx_dx2

    def heuristic_sigma(self,
                        x:Tensor,
                        xm: Tensor) -> Tensor:
        """
        Uses the median-heuristic for selecting the
        appropriate sigma for the RBF kernel based
        on the given samples.
        The kernel width is set to the media of the
        pairwise distances between x and xm.
        :param x: (Tensor) [N x D]
        :param xm: (Tensor) [M x D]
        :return:
        """

        with torch.no_grad():
            x1 = x.unsqueeze(-2)   # Make it into a column tensor
            x2 = xm.unsqueeze(-3)  # Make it into a row tensor

            pdist_mat = torch.sqrt(((x1 - x2) ** 2).sum(dim = -1)) # [N x M]
            kernel_width = torch.median(torch.flatten(pdist_mat))
            return kernel_width

    @abstractmethod
    def compute_score_gradients(self, x: Tensor, xm: Tensor = None):
        raise NotImplementedError

    def __call__(self, x: Tensor, xm: Tensor = None):
        return self.compute_score_gradients(x, xm)

# SSGE estimator from 'Repulsive ensembles are bayesian'
class SpectralSteinEstimator(BaseScoreEstimator):
    def __init__(self,
                 eta: float = None,
                 num_eigs: int = None,
                 device: Optional[str] = 'cpu' ) -> None:
        self.eta = eta
        self.num_eigs = num_eigs
        self.device = device

    def nystrom_method(self,
                       x: Tensor,
                       eval_points: Tensor,
                       eigen_vecs: Tensor,
                       eigen_vals: Tensor,
                       kernel_sigma: float) -> Tensor:
        """
        Implements the Nystrom method for approximating the
        eigenfunction (generalized eigenvectors) for the kernel
        at x using the M eval_points (x_m). It is given
        by -

         .. math::
            phi_j(x) = \frac{M}{\lambda_j} \sum_{m=1}^M u_{jm} k(x, x_m)

        :param x: (Tensor) Point at which the eigenfunction is evaluated [N x D]
        :param eval_points: (Tensor) Sample points from the data of ize M [M x D]
        :param eigen_vecs: (Tensor) Eigenvectors of the gram matrix [M x M]
        :param eigen_vals: (Tensor) Eigenvalues of the gram matrix [M x 2]
        :param kernel_sigma: (Float) Kernel width
        :return: Eigenfunction at x [N x M]
        """
        M = torch.tensor(eval_points.size(-2), dtype=torch.float)
        Kxxm = self.gram_matrix(x, eval_points, kernel_sigma)
        phi_x =  torch.sqrt(M) * Kxxm @ eigen_vecs

        phi_x *= 1. / eigen_vals[:,0] # Take only the real part of the eigenvals
                                      # as the Im is 0 (Symmetric matrix)
        return phi_x


    def compute_score_gradients(self,
                                x: Tensor,
                                xm: Tensor = None) -> Tensor:
        """
        Computes the Spectral Stein Gradient Estimate (SSGE) for the
        score function. The SSGE is given by

        .. math::
            \nabla_{xi} phi_j(x) = \frac{1}{\mu_j M} \sum_{m=1}^M \nabla_{xi}k(x,x^m) \phi_j(x^m)

            \beta_{ij} = -\frac{1}{M} \sum_{m=1}^M \nabla_{xi} phi_j (x^m)

            \g_i(x) = \sum_{j=1}^J \beta_{ij} \phi_j(x)

        :param x: (Tensor) Point at which the gradient is evaluated [N x D]
        :param xm: (Tensor) Samples for the kernel [M x D]
        :return: gradient estimate [N x D]
        """
        if xm is None:
            xm = x
            sigma = self.heuristic_sigma(xm, xm)
        else:
            # Account for the new data points too
            _xm = torch.cat((x, xm), dim=-2)
            sigma = self.heuristic_sigma(_xm, _xm)

        M = torch.tensor(xm.size(-2), dtype=torch.float)

        Kxx, dKxx_dx, _ = self.grad_gram(xm, xm, sigma)

        # Kxx = Kxx + eta * I
        if self.eta is not None:
            Kxx += self.eta * torch.eye(xm.size(-2)).to(self.device)

        eigen_vals, eigen_vecs = torch.eig(Kxx, eigenvectors=True)

        if self.num_eigs is not None:
            eigen_vals = eigen_vals[:self.num_eigs]
            eigen_vecs = eigen_vecs[:, :self.num_eigs]

        phi_x = self.nystrom_method(x, xm, eigen_vecs, eigen_vals, sigma) # [N x M]

        # Compute the Monte Carlo estimate of the gradient of
        # the eigenfunction at x
        dKxx_dx_avg = dKxx_dx.mean(dim=-3) #[M x D]

        beta = - torch.sqrt(M) * eigen_vecs.t() @ dKxx_dx_avg
        beta *= (1. / eigen_vals[:, 0].unsqueeze(-1))

        # assert beta.allclose(beta1), f"incorrect computation {beta - beta1}"
        g = phi_x @ beta # [N x D]
        return g

class RBF(torch.nn.Module):
    def __init__(self, sigma=None):
        super(RBF, self).__init__()

        self.sigma = sigma

    def median(self, tensor):
        tensor = tensor.flatten().sort()[0]
        length = tensor.shape[0]

        if length % 2 == 0:
            szh = length // 2
            kth = [szh - 1, szh]
        else:
            kth = [(length - 1) // 2]
        return tensor[kth].mean()

    def forward(self, X, Y):
        XX = X.matmul(X.t())
        XY = X.matmul(Y.t())
        YY = Y.matmul(Y.t())

        dnorm2 = -2 * XY + XX.diag().unsqueeze(1) + YY.diag().unsqueeze(0)

        # Apply the median heuristic (PyTorch does not give true median)
        if self.sigma is None:
            sigma = self.median(dnorm2.detach()) / (2 * torch.tensor(math.log(X.size(0) + 1)))
        else:
            sigma = self.sigma ** 2

        gamma = 1.0 / (2 * sigma)
        K_XY = (-gamma * dnorm2).exp()

        return K_XY
