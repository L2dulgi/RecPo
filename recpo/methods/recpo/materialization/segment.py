"""Local segment (q_a → q_b) of a canonicalized task query and its support score."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..procedure_kb import ProcedureKnowledgeBase

_NORM_EPS = 1e-6


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    active_views: tuple[str, ...]  # V_h, interface order
    retrieved: tuple[str, ...]  # skills with E(v, c_v(q_a), ω) = 1 for some v ∈ V_h, sorted


def query_nodes(kb: ProcedureKnowledgeBase, observations: np.ndarray) -> dict[str, np.ndarray]:
    """Per-view canonical node sequence c_v(α_v(q_j)) of a task query."""
    return {view: graph.canonicalize(observations) for view, graph in kb.graphs.items()}


def segment(kb: ProcedureKnowledgeBase, nodes: dict[str, np.ndarray], start: int, end: int) -> Segment:
    active = tuple(view for view, row in nodes.items() if row[start] != row[end])
    retrieved: set[str] = set()
    for view in active:
        retrieved.update(kb.effects[(view, int(nodes[view][start]))])
    return Segment(start, end, active, tuple(sorted(retrieved)))


def support(demanded: np.ndarray, stored: np.ndarray, mask: np.ndarray) -> float:
    """cos_W(demanded, stored); zero when either masked vector vanishes."""
    a = demanded * mask
    b = stored * mask
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < _NORM_EPS or nb < _NORM_EPS:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def stored_effect(kb: ProcedureKnowledgeBase, skill: str) -> np.ndarray:
    """μ^e_ω − μ^s_ω."""
    initiation, termination = kb.centroids[skill]
    return termination - initiation
