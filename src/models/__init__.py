# load base class
from .base_regressor import BaseRegressor

# load regression models
from .mlp import MLP
from .repulsive import RepulsiveEnsemble
from .bayesian import Bayesian

# load GMM variants
from .bayesian_gmm import GaussianMixtureBNN
from .repulsive_gmm import GaussianMixtureRepulsive
