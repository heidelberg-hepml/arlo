import os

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
        self.mean_path_amps = os.path.join(model_dir, 'means_amps.npy')
        self.std_path_amps = os.path.join(model_dir, 'stds_amps.npy')
        self.dtype = torch.get_default_dtype()
        try:
            # load from file
            self.mean = torch.from_numpy(np.load(self.mean_path)).to(self.dtype)
            self.std = torch.from_numpy(np.load(self.std_path)).to(self.dtype)
            self.mean_amps = torch.from_numpy(np.load(self.mean_path_amps)).to(self.dtype)
            self.std_amps = torch.from_numpy(np.load(self.std_path_amps)).to(self.dtype)
            self.written = True
        except FileNotFoundError:
            self.written = False

    def write(self, features, amps):
        self.mean = features.mean(axis=0)
        self.std = features.std(axis=0)
        np.save(self.mean_path, self.mean)
        np.save(self.std_path, self.std)
        self.mean_amps = amps.mean(axis=0)
        self.std_amps = amps.std(axis=0)
        np.save(self.mean_path_amps, self.mean_amps)
        np.save(self.std_path_amps, self.std_amps)
        self.written = True

    def __call__(self, features, amps, rev=False):
        if rev:
            transformed = features*self.std + self.mean
            transformed_amps = amps * self.std_amps + self.mean_amps
        else:
            if not self.written:
                self.write(features, amps)
            transformed = (features - self.mean)/(self.std + 1.e-10)
            transformed_amps = (amps - self.mean_amps)/(self.std_amps + 1.e-10)
        return transformed, transformed_amps


