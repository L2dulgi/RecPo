"""The two specifications every method receives: φ_Ω and φ_τ of the paper.

A procedure spec (φ_Ω) holds the knowledge-base demonstrations and the supplied views.
A method is built from it once. A task spec (φ_τ) holds a task demonstration, sparse
(a few waypoints) or dense (every frame). A method materializes each one. Neither
carries task labels, timestamps, or a waypoint gap.

A knowledge-base file is an ``.npz`` with ``observations`` (N, D) float32,
``skills`` (N,) per-step skill labels, and ``terminals`` (N,) demonstration ends.
Demonstrations keep file order × demo order. Every method's row alignment follows it.

A view is an opaque key with a projection onto observation dimensions. Methods may
use a key only for equality and lookup.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Demonstration:
    observations: np.ndarray  # (T, D) float32
    skills: tuple[str, ...]  # per-step skill label


@dataclass(frozen=True)
class View:
    key: str
    dims: np.ndarray  # (d_v,) intp


@dataclass(frozen=True)
class ProcedureSpec:
    """φ_Ω: what can be done."""

    demonstrations: tuple[Demonstration, ...]
    views: tuple[View, ...]

    @property
    def observation_dim(self) -> int:
        return int(self.demonstrations[0].observations.shape[1])


@dataclass(frozen=True)
class TaskSpec:
    """φ_τ: what should be done, a task demonstration of (K, D) observations.

    The first row is the current state.
    """

    observations: np.ndarray  # (K, D) float32

    def __post_init__(self) -> None:
        observations = np.ascontiguousarray(self.observations, dtype=np.float32)
        if observations.ndim != 2 or observations.shape[0] == 0:
            raise ValueError(
                f"task observations must be (K, D) with K > 0; got {observations.shape!r}")
        object.__setattr__(self, "observations", observations)


def load_demonstrations(
    files: Sequence[str | Path], *, max_per_file: int | None = None
) -> tuple[Demonstration, ...]:
    demos: list[Demonstration] = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            observations = np.asarray(data["observations"], dtype=np.float32)
            labels = data["skills"]
            skills = labels.tolist()  # str already for a unicode array
            if labels.dtype.kind != "U":
                skills = [str(s) for s in skills]
            terminals = np.asarray(data["terminals"], dtype=bool)
        bounds = [0] + [int(i) + 1 for i in np.flatnonzero(terminals)]
        count = len(bounds) - 1 if max_per_file is None else min(len(bounds) - 1, max_per_file)
        for start, end in zip(bounds[:count], bounds[1 : count + 1]):
            demos.append(Demonstration(
                np.ascontiguousarray(observations[start:end]), tuple(skills[start:end])))
    return tuple(demos)


def view_dims(entry: dict) -> np.ndarray:
    """A view entry's dimensions, from ``"dims": [d, ...]`` or from half-open
    ``"ranges": [[start, stop], ...]``, concatenated in the listed order."""
    if ("dims" in entry) == ("ranges" in entry):
        raise ValueError(f"view {entry.get('key')!r} needs exactly one of 'dims' or 'ranges'")
    if "dims" in entry:
        return np.asarray(entry["dims"], dtype=np.intp)
    parts = [np.arange(int(start), int(stop), dtype=np.intp) for start, stop in entry["ranges"]]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.intp)


def load_views(path: str | Path) -> tuple[View, ...]:
    """Read ``[{"key": ..., "dims" | "ranges": ...}, ...]`` in supplied order."""
    entries = json.loads(Path(path).read_text())
    return tuple(View(str(e["key"]), view_dims(e)) for e in entries)


def load_procedure_spec(
    files: Sequence[str | Path], views: Sequence[View], *, max_per_file: int | None = None
) -> ProcedureSpec:
    return ProcedureSpec(load_demonstrations(files, max_per_file=max_per_file), tuple(views))
