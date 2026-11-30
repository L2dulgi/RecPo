"""Segment binding: retrieved candidates → selected set Ω⁰_h → ordered ω̂_{h,1:L_h}.

    retrieved candidates (E at the active-view start nodes)
    ├── compatible branch: some signature covers V_h
    │   └── each compatible ω is projected on v*_ω if active, else on the active
    │       unidirectional views (all active views when there are none)
    └── fallback branch: no signature covers V_h
        └── ω is kept only when v*_ω is active with λ_ω(v*_ω) > 0, projected on v*_ω
selection: ρ_h(ω) ≥ threshold gate
    path operator: order Ω⁰_h on the active-view projection

Ablations replace the projection (uniform salience: every candidate on all of V_h),
the pool (effect compatibility: always the fallback branch), and the order
(local search: descending support).
"""
from __future__ import annotations

import numpy as np

from ..procedure_kb import ProcedureKnowledgeBase
from .components import Components
from .path_operator import Candidate, order_by_support, order_candidates
from .segment import Segment, stored_effect, support


def _dominant_projection(
    kb: ProcedureKnowledgeBase, skill: str, active: frozenset[str], backoff: np.ndarray | None,
    full: np.ndarray,
) -> np.ndarray | None:
    """W_ω,h on v*_ω, or None when a fallback-branch candidate is ineligible."""
    view, value = kb.dominant_view(skill)
    if value > 0.0 and view in active:
        return kb.view_masks[view].astype(np.float32)
    return backoff


def _uniform_projection(
    kb: ProcedureKnowledgeBase, skill: str, active: frozenset[str], backoff: np.ndarray | None,
    full: np.ndarray,
) -> np.ndarray:
    """W_ω,h on every active view."""
    return full


_PROJECTIONS = {"dominant": _dominant_projection, "uniform": _uniform_projection}


def bind_segment(
    kb: ProcedureKnowledgeBase, observations: np.ndarray, local: Segment, *, beam_width: int,
    components: Components,
) -> tuple[str, ...]:
    """ω̂_{h,1:L_h} for one segment of the abstracted query."""
    if not local.retrieved:
        return ()
    active = frozenset(local.active_views)
    full = kb.projection(local.active_views)
    compatible = () if components.compatibility == "effects" else tuple(
        skill for skill in local.retrieved
        if active.issubset(kb.signatures.get(skill, frozenset()))
    )
    if compatible:
        pool = compatible
        trusted = tuple(view for view in local.active_views if view in kb.unidirectional)
        backoff = kb.projection(trusted or local.active_views)
    else:
        pool = local.retrieved
        backoff = None

    project = _PROJECTIONS[components.salience]
    initiation = observations[local.start]
    termination = observations[local.end]
    demanded = termination - initiation
    selected: list[Candidate] = []
    for skill in pool:
        mask = project(kb, skill, active, backoff, full)
        if mask is None:
            continue
        rho = support(demanded, stored_effect(kb, skill), mask)
        if components.support_threshold is not None and rho < components.support_threshold:
            continue
        mu_s, mu_e = kb.centroids[skill]
        selected.append(Candidate(skill, float(rho), mu_s, mu_e))
    if components.path_search == "beam":
        ordered = order_candidates(selected, initiation, termination, full, beam_width=beam_width)
    else:
        ordered = order_by_support(selected)
    # Emission floor applied after ordering. Negative candidates still shape the path.
    scores = {candidate.skill: candidate.support for candidate in selected}
    return tuple(skill for skill in ordered if scores[skill] >= 0.0)
