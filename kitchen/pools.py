"""Empirical robot poses and object endpoint spread from the demonstration data.

The source is a directory of ``*.npz`` files with ``observations`` (T, 30),
per-step skill labels ``skills`` (T,) and ``skill_done`` (T,), which marks the
last step of each skill segment. Two robot pose sets are extracted per label:

* ``post``: the robot joints (first 9 dims) at the last step of a segment.
  Forward skills end in one of these poses.
* ``pre``: the robot joints shortly before the object starts to move. The
  object slice is smoothed with a Savitzky-Golay filter (window 15, order 3),
  contact begins at the first step whose smoothed displacement exceeds
  0.005, and the pose is taken 5 steps earlier. Segments whose contact starts
  within the first 5 steps are skipped. Reverse skills end in one of these
  poses.

The same files give, per object, the spread of its joint slice at segment
ends. Its per-dimension standard deviation scales the object endpoint noise.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from kitchen.errors import MissingPoolLabelsError
from kitchen.tasks import OBJECT_QPOS, OBJECTS

_ROBOT_DIM = 9
_OBJ_END = 30
_KEYPOINT_OFFSET = 5
_CONTACT_THRESHOLD = 0.005
_SG_WINDOW = 15
_SG_POLYORDER = 3


def _smooth(traj: np.ndarray) -> np.ndarray:
    """Savitzky-Golay smoothing along time, shrinking the window for short inputs."""
    window = _SG_WINDOW
    if window > len(traj):
        window = len(traj) if len(traj) % 2 == 1 else len(traj) - 1
    if window < _SG_POLYORDER + 2:
        return traj
    return savgol_filter(traj, window_length=window,
                         polyorder=_SG_POLYORDER, axis=0)


def _contact_start(segment: np.ndarray, idx: np.ndarray) -> int | None:
    """First step at which the smoothed object slice moves, or ``None``."""
    if segment.shape[0] < 2:
        return None
    obj = _smooth(segment[:, idx].astype(np.float64))
    moving = np.linalg.norm(np.diff(obj, axis=0), axis=1) > _CONTACT_THRESHOLD
    if not moving.any():
        return None
    return int(np.argmax(moving))


class RobotQposPool:
    """Per-label robot pose matrices for the ``post`` and ``pre`` phases."""

    def __init__(self, source_dir: str | Path):
        self._source_dir = str(source_dir)
        post: dict[str, list[np.ndarray]] = {}
        pre: dict[str, list[np.ndarray]] = {}
        endpoints: dict[str, list[np.ndarray]] = {obj: [] for obj in OBJECTS}

        for path in sorted(glob.glob(os.path.join(self._source_dir, "*.npz"))):
            with np.load(path) as d:
                obs = d["observations"]
                skills = d["skills"]
                done = d["skill_done"].astype(bool)
            if obs.ndim != 2 or obs.shape[1] < _OBJ_END or skills.size == 0:
                continue

            for label in np.unique(skills):
                mask = done & (skills == label)
                if mask.any():
                    post.setdefault(str(label), []).append(
                        obs[mask, :_ROBOT_DIM])

            seg_start = 0
            for t in range(1, len(skills) + 1):
                if t == len(skills) or skills[t] != skills[t - 1]:
                    self._add_pre(obs[seg_start:t], str(skills[seg_start]), pre)
                    seg_start = t

            for obj in OBJECTS:
                mask = done & (skills == obj)
                if mask.any():
                    endpoints[obj].append(obs[mask][:, OBJECT_QPOS[obj]])

        def concat(raw):
            return {k: np.concatenate(v, axis=0).astype(np.float64, copy=False)
                    for k, v in raw.items()}

        self._post = concat(post)
        self._pre = concat(pre)
        self.endpoint_std = {
            obj: np.concatenate(arrs, axis=0).astype(np.float64).std(axis=0)
            for obj, arrs in endpoints.items() if arrs
        }

    @staticmethod
    def _add_pre(segment, label, pre) -> None:
        idx = OBJECT_QPOS.get(label)
        if idx is None:
            return
        start = _contact_start(segment, idx)
        if start is None or start < _KEYPOINT_OFFSET:
            return
        k = start - _KEYPOINT_OFFSET
        pre.setdefault(label, []).append(segment[k:k + 1, :_ROBOT_DIM])

    def describe(self) -> dict[str, int]:
        """Number of ``post`` poses per label."""
        return {k: int(v.shape[0]) for k, v in self._post.items()}

    def sample(self, labels, rng, phase: str = "post"):
        """Draw one pose: a usable label uniformly, then a row uniformly.

        Returns ``(pose, (label, row))``.
        """
        pool = self._post if phase == "post" else self._pre
        usable = [lab for lab in labels if lab in pool and pool[lab].size > 0]
        if not usable:
            raise MissingPoolLabelsError(
                f"no {phase!r}-phase pool samples for any of {list(labels)!r}"
                f" in {self._source_dir}")
        label = str(rng.choice(usable))
        mat = pool[label]
        idx = int(rng.integers(mat.shape[0]))
        return mat[idx].copy(), (label, idx)
