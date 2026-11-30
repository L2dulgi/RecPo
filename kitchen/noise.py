"""Kitchen object noise for skill endpoints and bounded resets.

Gaussian noise scales each coordinate by its endpoint spread in the demonstrations.
Bounded mode samples initial and final object positions near their reference values.
"""
from __future__ import annotations

import logging
from typing import Mapping

import numpy as np

from kitchen.tasks import OBJECT_QPOS

_log = logging.getLogger(__name__)


class NoNoise:
    def sample(self, object_name, mean, rng, *, model=None):
        return np.asarray(mean, dtype=np.float64).copy()


class GaussianPerObject:
    def __init__(self, scale: float, std_table: Mapping[str, np.ndarray]):
        if scale < 0:
            raise ValueError(f"scale must be >= 0, got {scale}")
        self.scale = float(scale)
        self._std = {k: np.asarray(v, dtype=np.float64)
                     for k, v in std_table.items()}

    def sample(self, object_name, mean, rng, *, model=None):
        mean = np.asarray(mean, dtype=np.float64)
        std = self._std.get(object_name)
        if std is None:
            _log.warning("noise: no std for %r, using zero", object_name)
            return mean.copy()
        return mean + rng.normal(0.0, self.scale * std, size=mean.shape)


class BoundedObjectNoise:
    """Small uniform intervals around feasible start and end coordinates."""

    radius = 0.005

    def sample(self, object_name, mean, rng, *, model):
        result = np.array(mean, dtype=np.float64, copy=True)
        if object_name == "kettle":
            # The free joint stores translation followed by a quaternion.
            result[:3] += rng.uniform(-self.radius, self.radius, 3) / np.sqrt(3)
            result[3:] /= np.linalg.norm(result[3:])
            return result

        idx = OBJECT_QPOS[object_name]
        # Object scalar joint IDs equal their qpos addresses in the Kitchen XML.
        lo, hi = model.jnt_range[idx].T
        center = np.clip(result, lo, hi)
        width = np.minimum(self.radius / np.sqrt(len(idx)), 0.01 * (hi - lo))
        return rng.uniform(np.maximum(lo, center - width), np.minimum(hi, center + width))


def make_noise(scale: float, std_table: Mapping[str, np.ndarray]):
    """Gaussian endpoint noise, or none when ``scale`` is zero."""
    if scale == 0.0:
        return NoNoise()
    return GaussianPerObject(scale, std_table)
