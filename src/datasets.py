import os
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader
from utils import *
from transforms import *


def get_loaders(
    numpy_file,
    split_fractions,
    batch_size,
    transforms,
    device="cpu",
    shuffle=True,
    run_dir=None,
    num_workers=0,
):

    print("Dict of preprocessing is: ")
    print(transforms)

    train_dataset = ARLODataset(
        numpy_file,
        split_fractions=split_fractions,
        transform=transforms,
        split="train",
        device=device,
        run_dir=run_dir,
    )

    test_dataset = ARLODataset(
        numpy_file,
        split_fractions=split_fractions,
        transform=transforms,
        split="test",
        device=device,
        run_dir=run_dir,
    )

    val_dataset = ARLODataset(
        numpy_file,
        split_fractions=split_fractions,
        transform=transforms,
        split="valid",
        device=device,
        run_dir=run_dir,
    )

    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=lambda x: x
    )
    train_noshuffle_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=lambda x: x
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=lambda x: x
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=lambda x: x
    )

    print("Train dataloader of shape: ", train_dataset.features.shape)
    print("Test dataloader of shape: ", test_dataset.features.shape)
    print("Valid dataloader of shape: ", val_dataset.features.shape)

    return train_dataloader, test_dataloader, val_dataloader, train_noshuffle_dataloader


class ARLODataset(Dataset):
    """
    Dataset for ArloOnSpot
        numpy_file: path to numpy file with amplitudes
        split_fractions: split between test/train/val
        transform: set of preprocessing tranformations
        split: train/test/valid
        device: cpu or gpu

    """

    def __init__(
        self,
        numpy_file,
        split_fractions=[0.7, 0.2, 0.1],
        transform=None,
        split=None,
        device="cpu",
        run_dir=None,
    ):

        self.data = np.load(numpy_file)
        self.features, self.amps = self.data[:, :-1], self.data[:, -1:]
        self.split = split
        self.transform = transform
        if self.transform:
            for fn in self.transform:
                self.features, self.amps = fn(self.features, self.amps)

        self.features = torch.tensor(self.features, dtype=torch.get_default_dtype(), device=device)
        self.amps = torch.tensor(self.amps, dtype=torch.get_default_dtype(), device=device)

        total_size = len(self.features)
        trn_size = int(split_fractions[0] * total_size)
        # keep test and validation data the same
        # trn_size = int(0.7 * total_size)
        test_size = int(split_fractions[1] * total_size)
        val_size = total_size - trn_size - test_size

        if split == "train":
            self.features = self.features[:trn_size]
            self.amps = self.amps[:trn_size]
        elif split == "test":
            self.features = self.features[trn_size : trn_size + test_size]
            self.amps = self.amps[trn_size : trn_size + test_size]
        elif split == "valid":
            self.features = self.features[trn_size + test_size :]
            self.amps = self.amps[trn_size + test_size :]

    def __len__(
        self,
    ):
        return len(self.amps)

    def __getitem__(self, idx):
        return self.features[idx], self.amps[idx]

    def __getitems__(self, idx):
        sample_feat = self.features[idx]
        sample_amps = self.amps[idx]
        return sample_feat, sample_amps
