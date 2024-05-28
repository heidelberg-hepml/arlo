import numpy as np
import torch

class LogAmp(object):
    """
    Take the log of the amplitude
    """
    def __call__(self, features, amps, rev=False):
        if rev:
            transf_amp = np.exp(amps)
        else:
            transf_amp = np.log(amps)
        return features, transf_amp

class ExpandRepulsive(object):
    """
    Expand features and amplitudes to create
    the input for a repulsive ensemble
    """
    def __init__(self, channels=1):
        self.channels = channels

    def __call__(self, features, amps, rev=False):
        if rev:
            pass
        else:
            dims = features.shape
            transf_features = np.broadcast_to(features, (self.channels, dims[0], dims[1]))
            transf_amps = np.broadcast_to(amps, (self.channels, dims[0]))
        return transf_features, transf_amps

