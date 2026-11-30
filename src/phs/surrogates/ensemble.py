"""Deep ensemble (Lakshminarayanan, Pritzel and Blundell 2017) for one scalar output.

Each member is an MLP with SiLU activations whose two outputs are the mean and
the log-variance of a Gaussian; it is trained on the Gaussian negative
log-likelihood with Adam (full batch) and stopped early on a random validation
split. Members differ in initialisation and validation split. The ensemble
prediction is the moment-matched mixture: mean = average of member means,
variance = average of (member variance + member mean^2) - mean^2.

Inputs use the same fixed box scaling as the GP; outputs are standardised with
the training mean and standard deviation.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from phs.config import EnsembleConfig
from phs.surrogates.gp import scale_inputs


class _MLP(nn.Module):
    def __init__(self, d_in: int, hidden: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.SiLU()]
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        return out[:, 0], out[:, 1]


class DeepEnsemble:
    """Ensemble of Gaussian MLPs for one output.

    Args:
        cfg: ensemble settings.
        bounds: (d, 2) input box in SI units.
    """

    def __init__(self, cfg: EnsembleConfig, bounds: np.ndarray) -> None:
        self.cfg = cfg
        self.bounds = np.asarray(bounds, dtype=float)
        self.members: list[_MLP] = []
        self.y_mean = 0.0
        self.y_std = 1.0
        self.epochs: list[int] = []

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int) -> DeepEnsemble:
        """Train ``cfg.n_members`` members on (n, d) inputs and (n,) outputs."""
        torch.set_num_threads(1)
        c = self.cfg
        Z = torch.as_tensor(scale_inputs(X, self.bounds), dtype=torch.float64)
        y = np.asarray(y, dtype=float)
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) if y.std() > 0 else 1.0
        ys = torch.as_tensor((y - self.y_mean) / self.y_std, dtype=torch.float64)
        n = len(ys)
        n_val = max(1, math.ceil(c.val_fraction * n))
        log_floor = math.log(c.min_variance)
        self.members, self.epochs = [], []
        for m in range(c.n_members):
            gen = torch.Generator().manual_seed(seed * 1000 + m)
            torch.manual_seed(seed * 1000 + m)
            perm = torch.randperm(n, generator=gen)
            vi, ti = perm[:n_val], perm[n_val:]
            net = _MLP(Z.shape[1], c.hidden).double()
            opt = torch.optim.Adam(
                net.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay
            )
            best, best_state, best_epoch, wait = math.inf, None, 0, 0
            for epoch in range(c.max_epochs):
                net.train()
                opt.zero_grad()
                mu, logv = net(Z[ti])
                loss = _nll(mu, logv.clamp_min(log_floor), ys[ti])
                loss.backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    mu_v, logv_v = net(Z[vi])
                    val = float(_nll(mu_v, logv_v.clamp_min(log_floor), ys[vi]))
                if val < best - 1e-6:
                    best, best_state, best_epoch, wait = (
                        val,
                        copy.deepcopy(net.state_dict()),
                        epoch,
                        0,
                    )
                else:
                    wait += 1
                    if wait >= c.patience:
                        break
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            self.members.append(net)
            self.epochs.append(best_epoch)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mixture mean and standard deviation at (m, d) inputs, in output units."""
        if not self.members:
            raise RuntimeError("ensemble is not fitted")
        Z = torch.as_tensor(scale_inputs(X, self.bounds), dtype=torch.float64)
        log_floor = math.log(self.cfg.min_variance)
        mus, vars_ = [], []
        with torch.no_grad():
            for net in self.members:
                mu, logv = net(Z)
                mus.append(mu.numpy())
                vars_.append(np.exp(logv.clamp_min(log_floor).numpy()))
        mu_arr, var_arr = np.array(mus), np.array(vars_)
        mean = mu_arr.mean(axis=0)
        var = (var_arr + mu_arr**2).mean(axis=0) - mean**2
        return self.y_mean + self.y_std * mean, self.y_std * np.sqrt(np.maximum(var, 0.0))


def _nll(mu: torch.Tensor, logv: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean Gaussian negative log-likelihood (constant term dropped)."""
    return 0.5 * (logv + (y - mu) ** 2 / torch.exp(logv)).mean()
