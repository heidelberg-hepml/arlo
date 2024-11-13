import math
import torch
import torch.nn as nn
from itertools import pairwise

from vblinear import VBLinear
from networks.mlp import SimpleMLP


class DSI(nn.Module):
    """
    A modification of the simple MLP to apply a learnable preprocessing on the
    inputs based on the Deep Sets framework. Once the latent space vectors are
    generated for each particle, a sequence of momentum invariants is concatenated
    to them and fed to the MLP.
    """

    def __init__(self, params):
        """
        params: dicitionary with parameters
        """
        super().__init__()
        self.params = params
        self.params[
            "activation"
        ] = "nn.GELU"  # Try elu, but in there paper they used GELU
        self.n_particles = 5
        self.n_photons = 2
        self.n_gluons = 1
        self.channels = self.params.get("channels", 1)

        # get some needed dims
        self.pre_net_latent_dim = 64
        self.n_invariants = self.n_particles * (self.n_particles - 1) // 2

        # Define prenet model for initial states
        self.params_ini = self.params.copy()
        self.params_ini["input_dim"] = 4
        # Important to make sure that even if bayesian/repulsive = True, the first deepset parts are not
        self.params_ini["bayesian"] = False
        self.params_ini["bayesian_layers"] = [False for _ in self.params_ini["bayesian_layers"]]
        self.params_ini["repulsive"] = False
        self.params_ini["output_dim"] = self.pre_net_latent_dim
        self.prenet_ini = SimpleMLP(self.params_ini)

        # Define prenet model for photons
        # Use same params as initial states
        self.prenet_photon = SimpleMLP(self.params_ini)

        # Define prenet model for gluons
        # Use same params as initial states
        self.prenet_gluon = SimpleMLP(self.params_ini)

        # Define summary network
        self.params_net = self.params.copy()
        self.params_net["input_dim"] = (
            self.pre_net_latent_dim * self.n_particles + self.n_invariants
        )
        self.summary_net = SimpleMLP(self.params_net)

    def forward(self, x):
        particles = x[:, : 4 * self.n_particles].reshape(-1, self.n_particles, 4)
        invariants = x[:, 4 * self.n_particles :]

        deepset_ini = self.prenet_ini(particles[:, :2])
        deepset_ini = nn.Flatten()(deepset_ini)

        # Maybe instead of flatten sum over photons?
        deepset_photon = self.prenet_photon(particles[:, 2 : (2 + self.n_photons)])
        deepset_photon = nn.Flatten()(deepset_photon)

        # Maybe instead of flatten sum over gluons? Only relevant if more than one
        deepset_gluon = self.prenet_gluon(particles[:, 2 + self.n_photons :])
        deepset_gluon = nn.Flatten()(deepset_gluon)

        deepset = torch.cat((deepset_ini, deepset_photon, deepset_gluon), 1)

        latent_full = torch.cat((deepset, invariants), 1)

        return self.summary_net(latent_full)

class RepDSI(DSI):
    def forward(self, x):
        particles = x[0, :, : 4 * self.n_particles].reshape(-1, self.n_particles, 4)
        invariants = x[0, :, 4 * self.n_particles :]

        deepset_ini = self.prenet_ini(particles[:, :2])
        deepset_ini = nn.Flatten()(deepset_ini)

        # Maybe instead of flatten sum over photons?
        deepset_photon = self.prenet_photon(particles[:, 2 : (2 + self.n_photons)])
        deepset_photon = nn.Flatten()(deepset_photon)

        # Maybe instead of flatten sum over gluons? Only relevant if more than one
        deepset_gluon = self.prenet_gluon(particles[:, 2 + self.n_photons :])
        deepset_gluon = nn.Flatten()(deepset_gluon)

        deepset = torch.cat((deepset_ini, deepset_photon, deepset_gluon), 1)

        latent_full = torch.cat((deepset, invariants), 1)
        latent_full = latent_full[None, :, :].expand(self.channels, latent_full.shape[0], latent_full.shape[1])

        return self.summary_net(latent_full)

class SimpleDS(nn.Module):
    """
    A modification of the simple MLP to apply a learnable preprocessing on the
    inputs based on the Deep Sets framework. Once the latent space vectors are
    generated for each particle and fed to the MLP.
    """

    def __init__(self, params):
        """
        params: dicitionary with parameters
        """
        super().__init__()
        self.params = params
        self.params[
            "activation"
        ] = "nn.GELU"  # Try relu, but in there paper they used GELU
        self.n_particles = 5
        self.n_photons = 2
        self.n_gluons = 1

        # get some needed dims
        self.pre_net_latent_dim = 64

        # Define prenet model for initial states
        self.params_ini = self.params.copy()
        self.params_ini["input_dim"] = 4
        # Important to make sure that even if bayesian = True, the first deepset parts are not
        self.params_ini["bayesian"] = False
        self.params_ini["output_dim"] = self.pre_net_latent_dim
        self.prenet_ini = SimpleMLP(self.params_ini)

        # Define prenet model for photons
        # Use same params as initial states
        self.prenet_photon = SimpleMLP(self.params_ini)

        # Define prenet model for gluons
        # Use same params as initial states
        self.prenet_gluon = SimpleMLP(self.params_ini)

        # Define summary network
        self.params_net = self.params.copy()
        self.params_net["input_dim"] = self.pre_net_latent_dim * self.n_particles
        self.summary_net = SimpleMLP(self.params_net)

    def forward(self, x):
        particles = x.reshape(-1, self.n_particles, 4)

        deepset_ini = self.prenet_ini(particles[:, :2])
        deepset_ini = nn.Flatten()(deepset_ini)

        # Maybe instead of flatten sum over photons?
        deepset_photon = self.prenet_photon(particles[:, 2 : (2 + self.n_photons)])
        deepset_photon = nn.Flatten()(deepset_photon)

        # Maybe instead of flatten sum over gluons? Only relevant if more than one
        deepset_gluon = self.prenet_gluon(particles[:, 2 + self.n_photons :])
        deepset_gluon = nn.Flatten()(deepset_gluon)

        deepset = torch.cat((deepset_ini, deepset_photon, deepset_gluon), 1)

        return self.summary_net(deepset)
