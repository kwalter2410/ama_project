"""AMA training loop, wrapped as an sklearn estimator (fit / predict / predict_proba).

Training hyperparameters follow Section V of the paper:
    Adam, lr 0.01 with exponential decay ×0.9 every 50 steps (continuous, like Keras ExponentialDecay),
    batch 128, 150 epochs, no early stopping.
The whole (small) dataset is moved to the device once and batched by hand -> faster than a DataLoader.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from torch import nn

from src.models.ama import AMA


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = os.environ.get("AMA_DEVICE", "auto")  # parallel worker processes set AMA_DEVICE=cpu
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _AMABase(BaseEstimator):
    _task = "classification"

    def __init__(self, merge="add", tra_init="identity0.1", use_excitation=True, use_tra=True,
                 tra_mode="matmul", ln_eps=1e-5, epochs=150, batch_size=128, lr=0.01,
                 decay_rate=0.9, decay_steps=50, weight_decay=0.0,
                 seed=42, device="auto", verbose=False):
        self.merge, self.tra_init = merge, tra_init
        self.use_excitation, self.use_tra = use_excitation, use_tra
        self.tra_mode, self.ln_eps, self.weight_decay = tra_mode, ln_eps, weight_decay
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.decay_rate, self.decay_steps = decay_rate, decay_steps
        self.seed, self.device, self.verbose = seed, device, verbose

    # ------------------------------------------------------------------ fit
    def _prepare_y(self, y):
        raise NotImplementedError

    def fit(self, X, y):
        set_seed(self.seed)
        dev = get_device(self.device)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        y_t, n_out, loss_fn = self._prepare_y(np.asarray(y), dev)
        self.n_features_in_ = X.shape[1]
        self.model_ = AMA(X.shape[1], n_out, merge=self.merge, tra_init=self.tra_init,
                          use_excitation=self.use_excitation, use_tra=self.use_tra,
                          tra_mode=self.tra_mode, ln_eps=self.ln_eps).to(dev)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # lr(step) = lr0 * rate^(step / decay_steps), updated after every batch
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: self.decay_rate ** (step / self.decay_steps))
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        n = X.shape[0]
        self.history_ = []
        t0 = time.perf_counter()
        self.model_.train()
        for ep in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(dev)
            tot = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                loss = loss_fn(self.model_(X[idx]), y_t[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            self.history_.append(tot / n)
            if self.verbose and (ep % 25 == 0 or ep == self.epochs - 1):
                print(f"  epoch {ep:3d}  loss {self.history_[-1]:.4f}  lr {sched.get_last_lr()[0]:.5f}")
        self.fit_time_ = time.perf_counter() - t0
        self.model_.eval()
        return self

    @torch.no_grad()
    def _forward(self, X) -> np.ndarray:
        dev = next(self.model_.parameters()).device
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        return self.model_(X).cpu().numpy()

    @torch.no_grad()
    def attention(self, X) -> dict[str, np.ndarray]:
        """Intermediate attention tensors (S, Wl, Wlz, z, tra) for a preprocessed input X."""
        dev = next(self.model_.parameters()).device
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        return {k: v.cpu().numpy() for k, v in self.model_.attention(X).items()}


class AMAClassifier(ClassifierMixin, _AMABase):
    def _prepare_y(self, y, dev):
        self.classes_, y_enc = np.unique(y, return_inverse=True)  # classes present in the training fold
        return (torch.as_tensor(y_enc, dtype=torch.long, device=dev),
                len(self.classes_), nn.CrossEntropyLoss())

    def predict_proba(self, X):
        logits = self._forward(X)
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._forward(X).argmax(1)]


class AMARegressor(RegressorMixin, _AMABase):
    _task = "regression"

    def _prepare_y(self, y, dev):
        # standardise y with training-fold statistics (inverted again in predict)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() + 1e-12)
        y_s = (y - self.y_mean_) / self.y_std_
        return torch.as_tensor(y_s, dtype=torch.float32, device=dev).unsqueeze(1), 1, nn.MSELoss()

    def predict(self, X):
        return self._forward(X)[:, 0] * self.y_std_ + self.y_mean_
