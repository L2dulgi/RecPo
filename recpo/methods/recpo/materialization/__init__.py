"""Task Materialization φ(K_Ω, Q_τ) → Q̂_τ.

    task-demonstration rows
    ├── task-query abstraction: canonicalize, decision points, consolidation → J̄
    └── procedure-substrate materialization over J̄
        ├── segment binding per consecutive pair (segment_binding, path_operator)
        └── composition: earliest bindings, unique covering order (composition)

``materialize_segments`` keeps the per-segment structure behind the chain for gated
execution; ``rebind`` rematerializes one segment from a live observation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..procedure_kb import ProcedureKnowledgeBase
from .components import Components
from .composition import earliest_bindings, unique_covering_order
from .query_abstraction import abstract_points
from .segment import Segment, query_nodes, segment
from .segment_binding import bind_segment

BEAM_WIDTH = 8


@dataclass(frozen=True)
class BoundSegment:
    segment: Segment  # start/end query indices j_h, j_{h+1} and active views V_h
    targets: dict[str, int]  # c_v(q_{j_{h+1}}) for v ∈ V_h
    binding: tuple[str, ...]  # ω̂_{h,1:L_h}


@dataclass(frozen=True)
class Materialization:
    chain: tuple[str, ...]  # the executable chain, exactly as ``materialize`` returns it
    segments: tuple[BoundSegment, ...]
    owners: tuple[int, ...]  # per chain skill, the segment that first bound it
    observations: np.ndarray  # the task query, (T, D) float32
    nodes: dict[str, np.ndarray]  # c_v(α_v(q_j)) per view


def materialize_segments(
    kb: ProcedureKnowledgeBase, query: np.ndarray, *, beam_width: int = BEAM_WIDTH,
    components: Components = Components(),
) -> Materialization:
    """The executable skill chain of a task query, with its segments and their bindings."""
    observations = np.asarray(query, dtype=np.float32)
    if observations.ndim != 2 or observations.shape[0] == 0:
        raise ValueError(f"query obs must be (T, D) with T > 0; got {observations.shape!r}")
    nodes = query_nodes(kb, observations)
    points = abstract_points(kb, observations, nodes, components)
    segments = []
    for a, b in zip(points, points[1:]):
        local = segment(kb, nodes, a, b)
        binding = bind_segment(kb, observations, local, beam_width=beam_width,
                               components=components)
        targets = {view: int(nodes[view][b]) for view in local.active_views}
        segments.append(BoundSegment(local, targets, binding))
    chain = earliest_bindings(bound.binding for bound in segments)
    if components.covering_order:
        chain = unique_covering_order(chain, kb.adjacency)
    owners = tuple(next(h for h, bound in enumerate(segments) if skill in bound.binding)
                   for skill in chain)
    return Materialization(tuple(chain), tuple(segments), owners, observations, nodes)


def materialize(
    kb: ProcedureKnowledgeBase, query: np.ndarray, *, beam_width: int = BEAM_WIDTH,
    components: Components = Components(),
) -> list[str]:
    """The executable skill chain of a task query."""
    return list(materialize_segments(kb, query, beam_width=beam_width,
                                     components=components).chain)


def rebind(
    kb: ProcedureKnowledgeBase, current: np.ndarray, goal: np.ndarray, *, beam_width: int,
    components: Components,
) -> tuple[str, ...]:
    """ω̂ for the segment (current observation → q_{j_{h+1}}), bound as in ``materialize``."""
    observations = np.stack([current, goal]).astype(np.float32)
    local = segment(kb, query_nodes(kb, observations), 0, 1)
    return bind_segment(kb, observations, local, beam_width=beam_width, components=components)


__all__ = ["BEAM_WIDTH", "BoundSegment", "Components", "Materialization", "abstract_points",
           "materialize", "materialize_segments", "rebind"]
