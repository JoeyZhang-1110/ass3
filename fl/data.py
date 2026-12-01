"""Data loading, preprocessing and per-client train/validation splitting.

The Canvas data follows the LEAF FEMNIST convention: pixels are floats in
[0, 1] with WHITE background (=1.0) and dark ink (~0.0).  We invert the image
(x -> 1 - x) so that background is 0 and ink is positive; this is a linear
map, so Laplace noise added to the raw image is equivalent (up to a sign that
the symmetric Laplace distribution does not care about) to noise added after
inversion.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "Assignment3-data")
NUM_CLASSES = 62
IMG_PIXELS = 28 * 28


def class_name(c: int) -> str:
    """0-9 digits, 10-35 upper case, 36-61 lower case (LEAF/EMNIST ByClass order)."""
    if c < 10:
        return str(c)
    if c < 36:
        return chr(ord("A") + c - 10)
    return chr(ord("a") + c - 36)


@dataclass
class ClientData:
    cid: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor

    @property
    def n_train(self) -> int:
        return int(self.y_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.y_val.shape[0])


@dataclass
class FederatedData:
    clients: list[ClientData]
    x_test: torch.Tensor
    y_test: torch.Tensor
    meta: dict = field(default_factory=dict)

    @property
    def num_clients(self) -> int:
        return len(self.clients)


def load_raw(data_dir: str = DATA_DIR):
    train = np.load(os.path.join(data_dir, "train_data.npy"), allow_pickle=True)
    test = np.load(os.path.join(data_dir, "test_data.npy"), allow_pickle=True)
    raw_clients = []
    for cid, c in enumerate(train):
        x = np.asarray(c["images"], dtype=np.float32).reshape(-1, 28, 28)
        y = np.asarray(c["labels"], dtype=np.int64).reshape(-1)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"client {cid}: {x.shape[0]} images but {y.shape[0]} labels")
        raw_clients.append((x, y))
    xt = np.asarray(test[0]["images"], dtype=np.float32).reshape(-1, 28, 28)
    yt = np.asarray(test[0]["labels"], dtype=np.int64).reshape(-1)
    return raw_clients, (xt, yt)


def preprocess(x: np.ndarray) -> np.ndarray:
    """Invert to ink-positive and flatten.  No clipping: values outside [0,1]
    (which appear after Laplace perturbation) are kept, because clipping would
    make the noise biased (E[clip(x+e)] != x)."""
    return (1.0 - x).reshape(x.shape[0], -1).astype(np.float32)


def split_indices(n: int, val_frac: float, rng: np.random.Generator):
    """Random 80/20 split that is safe for tiny clients.

    Edge cases: n == 0 -> nothing; n == 1 -> the single sample goes to train
    (a client that cannot train is useless); otherwise at least one sample in
    each split.
    """
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    perm = rng.permutation(n)
    if n == 1:
        return perm, np.array([], dtype=int)
    n_val = int(round(val_frac * n))
    n_val = min(max(n_val, 1), n - 1)
    return perm[n_val:], perm[:n_val]


def laplace_noise(shape, b: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-centred Laplace noise with scale b (density exp(-|x|/b)/(2b)).
    b == 0 returns exact zeros (no perturbation); b < 0 is rejected."""
    if b < 0:
        raise ValueError("noise scale b must be >= 0")
    if b == 0:
        return np.zeros(shape, dtype=np.float32)
    return rng.laplace(loc=0.0, scale=b, size=shape).astype(np.float32)


def build_federated(val_frac: float = 0.2, split_seed: int = 0, noise_b: float = 0.0,
                    noise_seed: int = 1234, perturb_val: bool = True,
                    data_dir: str = DATA_DIR, device: str = "cpu") -> FederatedData:
    """Load the data, split each client's local data 80/20 and optionally
    perturb every client's LOCAL data with Laplace noise of scale b.

    The test set is never perturbed and never used for training.  The split
    depends only on split_seed, so the same samples are in train/val for every
    noise level (making noise sweeps a controlled comparison).
    Each client gets its own noise stream (seeded by noise_seed + cid) so the
    noise one client receives does not depend on any other client.
    """
    raw_clients, (xt, yt) = load_raw(data_dir)
    rng_split = np.random.default_rng(split_seed)
    clients = []
    for cid, (x, y) in enumerate(raw_clients):
        tr, va = split_indices(len(y), val_frac, rng_split)
        if noise_b > 0:
            rng_n = np.random.default_rng(noise_seed + cid)
            x = x + laplace_noise(x.shape, noise_b, rng_n)
            if not perturb_val:
                x[va] = raw_clients[cid][0][va]
        xp = preprocess(x)
        clients.append(ClientData(
            cid=cid,
            x_train=torch.from_numpy(xp[tr]).to(device),
            y_train=torch.from_numpy(y[tr]).to(device),
            x_val=torch.from_numpy(xp[va]).to(device),
            y_val=torch.from_numpy(y[va]).to(device),
        ))
    return FederatedData(
        clients=clients,
        x_test=torch.from_numpy(preprocess(xt)).to(device),
        y_test=torch.from_numpy(yt).to(device),
        meta=dict(val_frac=val_frac, split_seed=split_seed, noise_b=noise_b,
                  noise_seed=noise_seed, perturb_val=perturb_val),
    )


def build_clean_val(fd_seed_split: int = 0, val_frac: float = 0.2, device: str = "cpu"):
    """Clean (un-perturbed) validation tensors with the SAME split as a noisy run."""
    clean = build_federated(val_frac=val_frac, split_seed=fd_seed_split, noise_b=0.0, device=device)
    return clean
