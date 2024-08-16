import os

import numpy as np
import torch

class LogAmp(object):
    """
    Take the log of the amplitude
    """
    def __call__(self, features, amps, rev=False, is_sigma=False, sigmas2=None):
        if rev:
            if is_sigma:
                transf_amp = sigmas2 * np.exp(2*amps)
            else:
                transf_amp = np.exp(amps)
        else:
            transf_amp = np.log(amps)
        return features, transf_amp

class StandardizeFromFile(object):
    """
    Standardize features 
        mean_path: path to `.npy` file containing means of the features 
        std_path: path to `.npy` file containing standard deviations of the features
        create: whether or not to calculate and save mean/std based on first call
    """

    def __init__(self, model_dir):

        self.model_dir = model_dir
        self.mean_path = os.path.join(model_dir, 'means.npy')
        self.std_path = os.path.join(model_dir, 'stds.npy')
        self.dtype = torch.get_default_dtype()
        try:
            # load from file
            self.mean = torch.from_numpy(np.load(self.mean_path)).to(self.dtype)
            self.std = torch.from_numpy(np.load(self.std_path)).to(self.dtype)
            self.written = True
        except FileNotFoundError:
            self.written = False

    def write(self, features, amps):
        self.mean = features.mean(axis=0)
        amp_mean = amps.mean(0)
        self.mean = np.concatenate((self.mean, amp_mean), axis=-1)

        self.std = features.std(axis=0)
        amp_std = amps.std(axis=0)
        self.std = np.concatenate((self.std, amp_std), axis=-1)

        np.save(self.mean_path, self.mean)
        np.save(self.std_path, self.std)
        self.written = True

    def __call__(self, features, amps, rev=False, is_sigma=False, sigmas2=None):
        if rev:
            transformed = features*self.std[:-1] + self.mean[:-1]
            if is_sigma:
                t_amps = sigmas2 * (self.std[-1])**2
            else:
                # print(amps.shape)
                # print(self.std[-1].shape)
                t_amps = amps*self.std[-1] + self.mean[-1]
        else:
            if not self.written:
                self.write(features, amps)
            transformed = (features - self.mean[:-1])/(self.std[:-1] + 1.e-10)
            t_amps = (amps - self.mean[-1])/(self.std[-1] + 1.e-10)
        return transformed, t_amps


