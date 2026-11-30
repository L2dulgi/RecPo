"""Goal candidates: which route frames SR and SSR aim at this step.

The plan retrieves toward every candidate and keeps the lowest score, the earlier
candidate on ties. ``goal_rule`` names the rule:

* ``"next"`` (the default and only built-in rule): a monotone pointer moves just past the
  route frame nearest the observation (:func:`advance_pointer`). SR aims at that frame,
  SSR at it and the following ``window - 1`` frames.
* ``"module:Class"``: a rule class imported on use and built as
  ``Class(route, window=window, **goal_options)``, with a ``candidates(q)`` method.
"""
from __future__ import annotations

import importlib
from typing import Sequence

import numpy as np


def advance_pointer(route: np.ndarray, q: np.ndarray, pointer: int) -> int:
    """Monotone waypoint pointer: move just past the nearest route frame, never back."""
    nn_idx = nearest_frame(route, q)
    if nn_idx >= pointer:
        return min(nn_idx + 1, int(route.shape[0]) - 1)
    return pointer


def nearest_frame(route: np.ndarray, q: np.ndarray) -> int:
    """Index of the route frame nearest ``q`` (L2, the first on ties)."""
    return int(np.argmin(np.linalg.norm(route - q[None, :], axis=1)))


class NextGoal:
    """The ``"next"`` rule: the pointer frame and the ``window - 1`` frames after it."""

    def __init__(self, route: np.ndarray, *, window: int = 1) -> None:
        self._route = route
        self._window = max(1, int(window))
        self.pointer = 1

    def candidates(self, q: np.ndarray) -> Sequence[int]:
        last = int(self._route.shape[0]) - 1
        if last <= 0:
            return (0,)
        self.pointer = advance_pointer(self._route, q, self.pointer)
        return range(self.pointer, min(last, self.pointer + self._window - 1) + 1)


def goal_rule_class(name: str) -> type:
    """The rule class named by ``goal_rule``."""
    if name == "next":
        return NextGoal
    module, sep, attr = name.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"unknown goal_rule {name!r}; expected 'next' or 'module:Class'")
    return getattr(importlib.import_module(module), attr)


def make_goal_rule(name: str, route: np.ndarray, *, window: int = 1,
                   options: dict | None = None):
    return goal_rule_class(name)(route, window=window, **(options or {}))
