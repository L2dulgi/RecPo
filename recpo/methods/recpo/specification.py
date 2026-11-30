"""Procedure-side specification φ_Ω: procedure records, procedure sequences, views.

The Procedure Knowledge Base is a function of this specification only. Records follow
store order (file × demo × time), which fixes every downstream row alignment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...specs import ProcedureSpec
from ...utils.runs import run_endpoints, skill_runs


@dataclass(frozen=True)
class ProcedureView:
    """View interface v: the projection α_v (observation dims); δ_v(z, z') = z' − z."""

    key: str
    dims: np.ndarray  # (d_v,) intp


@dataclass(frozen=True)
class ProcedureSpecification:
    """Records x_i = (s_i, s'_i, ω_i) in store order, their procedure sequences, views."""

    starts: np.ndarray  # (N, D) f32, s_i
    ends: np.ndarray  # (N, D) f32, s'_i
    skills: tuple[str, ...]  # ω_i
    sequences: tuple[tuple[str, ...], ...]  # executed skill order per procedure demo
    views: tuple[ProcedureView, ...]

    @property
    def observation_dim(self) -> int:
        return int(self.starts.shape[1])


def procedure_specification(procedure: ProcedureSpec) -> ProcedureSpecification:
    """Records from the procedure spec's demonstrations and its opaque views."""
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    skills: list[str] = []
    sequences: list[tuple[str, ...]] = []
    for demo in procedure.demonstrations:
        if not demo.skills:
            continue
        first, last = skill_runs(demo.skills)
        run_starts, run_ends = run_endpoints(demo.observations, first, last)
        starts.append(run_starts)
        ends.append(run_ends)
        sequence = tuple(str(demo.skills[t]) for t in first)
        skills.extend(sequence)
        sequences.append(sequence)
    return ProcedureSpecification(
        starts=np.concatenate(starts).astype(np.float32, copy=False),
        ends=np.concatenate(ends).astype(np.float32, copy=False),
        skills=tuple(skills),
        sequences=tuple(sequences),
        views=tuple(ProcedureView(key=v.key, dims=np.asarray(v.dims, dtype=np.intp))
                    for v in procedure.views),
    )
