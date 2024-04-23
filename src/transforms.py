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
