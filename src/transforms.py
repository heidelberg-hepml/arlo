import os

import numpy as np
import torch
import itertools


class AugLogInvariants:
    "Concatenate the logs of the invariants to the features"

    def __init__(self):

        self.n_particles = 5  # hard coded for now
        self.n_invariants = self.n_combinations(self.n_particles - 1)

    def n_combinations(self, n: int) -> int:
        return (n * (n + 1)) // 2

    def log_lorentz_product(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        prod = (
            p1[..., 0] * p2[..., 0]
            - p1[..., 1] * p2[..., 1]
            - p1[..., 2] * p2[..., 2]
            - p1[..., 3] * p2[..., 3]
        )
        return np.log(prod)

    def get_log_invariants(self, features: np.ndarray) -> np.ndarray:
        mom_rep = features.reshape(-1, self.n_particles, 4)
        indices = np.array(list(itertools.combinations(range(self.n_particles), 2)))
        id_1 = indices[..., 0]
        id_2 = indices[..., 1]
        invariants = self.log_lorentz_product(mom_rep[:, id_1], mom_rep[:, id_2])
        return invariants

    def __call__(self, features, amps, rev=False, is_sigma=False, sigmas2=None):
        if rev:
            if is_sigma:
                transformed = features
            else:
                transformed = features[:, 4 * self.n_particles :]
        else:
            invariants = self.get_log_invariants(features)
            transformed = np.concatenate((features, invariants), axis=-1)
        return transformed, amps


class LogAmp(object):
    """
    Take the log of the amplitude
    """

    def __call__(self, features, amps, rev=False, is_sigma=False, sigmas2=None):
        if rev:
            if is_sigma:
                transf_amp = sigmas2 * np.exp(2 * amps)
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
        self.mean_path = os.path.join(model_dir, "means.npy")
        self.std_path = os.path.join(model_dir, "stds.npy")
        try:
            # load from file
            self.mean = np.load(self.mean_path)
            self.std = np.load(self.std_path)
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
            if is_sigma:
                transformed = features
                t_amps = sigmas2 * ((self.std[-1]) ** 2)
            else:
                transformed = features * self.std[:-1] + self.mean[:-1]
                t_amps = amps * self.std[-1] + self.mean[-1]
        else:
            if not self.written:
                self.write(features, amps)
            transformed = (features - self.mean[:-1]) / (self.std[:-1] + 1.0e-10)
            t_amps = (amps - self.mean[-1]) / (self.std[-1] + 1.0e-10)
        return transformed, t_amps


class AddGaussNoise(object):
    """
    Add Gaussian noise to the amplitudes
        mean: mean of the Gaussian distribution
        std: standard deviation of the Gaussian distribution
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, features, amps, rev=False, is_sigma=False, sigmas2=None):
        if rev:
            if is_sigma:
                return features, sigmas2
            else:
                return features, amps
        else:
            noise = np.random.normal(loc=self.mean, scale=self.std, size=amps.shape)
            amps += noise
            return features, amps


class AddRelGaussNoise(object):
    """
    Add Gaussian noise to the amplitudes
        mean: mean of the Gaussian distribution
        std: standard deviation of the Gaussian distribution
        noise_fraction: noise scaling relative to amps
    """

    def __init__(self, mean, noise_fraction):
        self.mean = mean
        self.std = noise_fraction

    def __call__(self, features, amps, rev=False, is_sigma=False, sigmas2=None):
        if rev:
            if is_sigma:
                return features, sigmas2
            else:
                return features, amps
        else:
            noise = np.random.normal(
                loc=self.mean, scale=(self.std * amps), size=amps.shape
            )
            amps += noise
            return features, amps
