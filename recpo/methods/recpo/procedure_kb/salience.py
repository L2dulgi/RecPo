"""Dependency salience d_{i,v} and the skill-view predictivity λ_ω(v) it induces.

d_{i,v} is the skill-label purity of the k⁺ = 32 nearest view-local effects of record
i (itself included, excluded from the ratio). λ_ω(v) is its mean over the records of
ω, max-normalized over views. The view-response and local-contrast components of the
salience mark do not reach materialization and are not computed.
"""
from __future__ import annotations

import numpy as np

from ....utils.nearest import stable_self_knn

_K_NEAREST = 32
_EPS = 1e-6


def _nearest_effects(effects: np.ndarray) -> np.ndarray:
    """``(N, min(k⁺, N))`` nearest-effect rows per record, self included (float64 L2,
    ascending, lowest row on ties)."""
    return stable_self_knn(effects, _K_NEAREST)


def skill_view_predictivity(
    effects_by_view: dict[str, np.ndarray], skills: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    """λ_ω(v) for every stored skill ω and view v (views in interface order)."""
    views = list(effects_by_view)
    labels = np.asarray(skills)
    n = len(labels)
    purity = np.zeros((n, len(views)), dtype=np.float32)
    own = np.arange(n, dtype=np.int64)[:, None]
    codes = np.unique(labels, return_inverse=True)[1].reshape(-1)  # label equality as ints
    for column, view in enumerate(views):
        neighbors = _nearest_effects(effects_by_view[view])
        others = neighbors != own
        same = (codes[neighbors] == codes[:, None]) & others
        count = others.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(count > 0, same.sum(axis=1) / np.maximum(count, 1), 0.0)
        purity[:, column] = ratio.astype(np.float32, copy=False)

    predictivity: dict[str, dict[str, float]] = {}
    for skill in sorted(set(labels.tolist())):
        mean = purity[np.flatnonzero(labels == skill)].mean(axis=0)
        average = {view: float(mean[column]) for column, view in enumerate(views)}
        peak = max(average.values())
        predictivity[str(skill)] = (
            {view: 0.0 for view in average}
            if peak <= _EPS
            else {view: float(value / peak) for view, value in average.items()}
        )
    return predictivity
