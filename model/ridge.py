"""
Pooled ridge regression that falls back to the average when there is no signal.

Replaces the 164k-parameter Transformer: 9 years hold only ~280 independent 8-day
periods, and on simulated markets with a known trend the network lost to this.

Power on simulated markets of this size (6 years of training, 18 stocks): a planted
lead with correlation 0.20 to 8-day returns is used 75% of the time, 0.15 54%, 0.08 29%;
with no lead at all, 12%, at no measurable cost in error. So "no usable signal"
rules out a strong effect, not a faint one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# In units of the sample size. inf = ignore every feature, predict the mean.
PENALTIES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf)
N_CV = 5


@dataclass
class Ridge:
    mean: np.ndarray      # [stocks] average target
    scale: np.ndarray     # [stocks] std of the target
    f_mean: np.ndarray    # [features]
    f_std: np.ndarray
    weights: np.ndarray   # [features]
    penalty: float

    @property
    def informed(self) -> bool:
        """False = validation rejected every feature, so this only knows the average."""
        return bool(np.isfinite(self.penalty))

    def predict(self, F: np.ndarray) -> np.ndarray:
        """F [days, stocks, features] -> [days, stocks]; NaN features give NaN."""
        Z = np.clip((F - self.f_mean) / self.f_std, -4, 4)
        return self.mean + self.scale * (Z @ self.weights)


def _means(y: np.ndarray, horizon: int) -> np.ndarray:
    """Per-stock means, pulled towards the common mean by how noisy they are."""
    m, common = np.nanmean(y, axis=0), np.nanmean(y)
    if len(m) < 3:
        return m
    noise = np.nanvar(y, axis=0) * horizon / np.isfinite(y).sum(axis=0)   # overlapping targets
    spread = max(0.0, np.nanvar(m, ddof=1) - np.nanmean(noise))
    return common + spread / (spread + noise) * (m - common)


def _fit(F, y, horizon, penalties) -> list[Ridge]:
    ok = np.isfinite(F).all(axis=2) & np.isfinite(y)
    y = np.where(ok, y, np.nan)
    X, stock = F[ok], np.nonzero(ok)[1]
    f_mean, f_std = X.mean(axis=0), X.std(axis=0) + 1e-9
    mean, scale = _means(y, horizon), np.nanstd(y, axis=0) + 1e-9
    Z = np.clip((X - f_mean) / f_std, -4, 4)
    t = (y[ok] - mean[stock]) / scale[stock]
    G, b = Z.T @ Z / len(Z), Z.T @ t / len(Z)
    return [Ridge(mean, scale, f_mean, f_std,
                  np.zeros(len(b)) if np.isinf(lam) else np.linalg.solve(G + lam * np.eye(len(b)), b),
                  float(lam)) for lam in penalties]


def choose_penalty(F, y, horizon) -> float:
    """
    Cross-validate over contiguous blocks of days, dropping `gap` days around each.
    Of all penalties within one standard error of the best, take the STRONGEST, so
    features are used only when they clearly pay for themselves.
    """
    n, gap = len(y), horizon + 1
    err = np.full((N_CV, len(PENALTIES)), np.nan)
    for k, block in enumerate(np.array_split(np.arange(n), N_CV)):
        keep = np.r_[0:max(0, block[0] - gap), min(n, block[-1] + 1 + gap):n]
        for j, m in enumerate(_fit(F[keep], y[keep], horizon, PENALTIES)):
            err[k, j] = np.nanmean(((m.predict(F[block]) - y[block]) / m.scale) ** 2)
    best = int(err.mean(axis=0).argmin())
    worse = err - err[:, [best]]
    se = worse.std(axis=0, ddof=1) / np.sqrt(N_CV)
    return PENALTIES[max(np.nonzero(worse.mean(axis=0) <= se)[0])]


def fit_ridge(F: np.ndarray, y: np.ndarray, horizon: int) -> Ridge:
    """F [days, stocks, features], y [days, stocks]; rows in time order."""
    return _fit(F, y, horizon, [choose_penalty(F, y, horizon)])[0]


def bootstrap_ridge(F, y, horizon, penalty, n_models=50, seed=0) -> list[Ridge]:
    """The same model refitted on resampled blocks of days: how sure are we of a forecast?"""
    rng, n, block = np.random.default_rng(seed), len(y), 5 * horizon
    out = []
    for _ in range(n_models):
        starts = rng.integers(0, n, int(np.ceil(n / block)))
        days = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        out += _fit(F[days], y[days], horizon, [penalty])
    return out
