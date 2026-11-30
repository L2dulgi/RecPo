"""Maximal same-skill runs of a demonstration, the procedure records every method reads."""
from __future__ import annotations

from itertools import compress
from operator import ne
from typing import Sequence

import numpy as np


def skill_runs(skills: Sequence[str]) -> tuple[list[int], list[int]]:
    """``(first, last)`` frame of every maximal run of equal consecutive labels, in order.

    A label change at frame ``t`` ends the previous run at ``t - 1``.
    """
    count = len(skills)
    if count == 0:
        return [], []
    labels = tuple(skills)
    changes = list(compress(range(1, count), map(ne, labels[1:], labels[:-1])))
    return [0] + changes, [t - 1 for t in changes] + [count - 1]


def run_endpoints(observations: np.ndarray, first: list[int], last: list[int]
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The observation rows at the runs' first and last frames, as float32."""
    obs = np.asarray(observations)
    return (np.asarray(obs[first], dtype=np.float32), np.asarray(obs[last], dtype=np.float32))
