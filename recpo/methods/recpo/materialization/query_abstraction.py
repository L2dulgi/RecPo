"""Task-query abstraction Q_τ → Q̄_τ.

    decision points ........ steps where a skill-bearing view changes node, plus ends
    └── consolidation ...... drop an interior point when one new skill explains the
                             merged segment about as well as the weaker side
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..procedure_kb import ProcedureKnowledgeBase
from .components import Components
from .segment import segment, stored_effect, support

_DROP_TOLERANCE = 0.05


def decision_points(kb: ProcedureKnowledgeBase, nodes: dict[str, np.ndarray]) -> list[int]:
    """J: 0, every step at which a skill-bearing view changes node, and the last step."""
    bearing = kb.skill_bearing_views() or frozenset(nodes)
    total = len(next(iter(nodes.values())))
    points = [0]
    for t in range(1, total):
        if any(nodes[view][t] != nodes[view][t - 1] for view in bearing):
            points.append(t)
    if points[-1] != total - 1:
        points.append(total - 1)
    return points


def _best_explanation(
    kb: ProcedureKnowledgeBase, observations: np.ndarray, nodes: dict[str, np.ndarray],
    start: int, end: int, components: Components,
) -> tuple[str | None, float]:
    """The best explanation of a window and its support.

    Under signature compatibility, skills must cover the active views and support is
    divided by signature size. Under effect compatibility, raw support ranks them.
    """
    local = segment(kb, nodes, start, end)
    mask = kb.projection(local.active_views)
    demanded = observations[end] - observations[start]
    required = frozenset(local.active_views)
    best, best_support, best_adjusted = None, 0.0, -np.inf
    for skill in local.retrieved:
        signature = kb.signatures.get(skill, frozenset())
        conditioned = components.compatibility == "signature"
        if conditioned and not required.issubset(signature):
            continue
        rho = support(demanded, stored_effect(kb, skill), mask)
        if components.support_threshold is not None and rho < components.support_threshold:
            continue
        adjusted = float(rho) / float(max(len(signature), 1)) if conditioned else float(rho)
        if adjusted > best_adjusted:
            best, best_support, best_adjusted = skill, float(rho), adjusted
    return best, best_support


def consolidate(
    kb: ProcedureKnowledgeBase, observations: np.ndarray, nodes: dict[str, np.ndarray],
    points: Sequence[int], components: Components,
) -> list[int]:
    """Greedily drop the first interior point whose merged segment gets a new explanation."""
    current = list(points)
    while len(current) > 2:
        for index in range(1, len(current) - 1):
            left, middle, right = current[index - 1], current[index], current[index + 1]
            left_skill, left_support = _best_explanation(kb, observations, nodes, left, middle, components)
            right_skill, right_support = _best_explanation(kb, observations, nodes, middle, right, components)
            merged_skill, merged_support = _best_explanation(kb, observations, nodes, left, right, components)
            if merged_skill is None or merged_skill in (left_skill, right_skill):
                continue
            if merged_support + _DROP_TOLERANCE < min(left_support, right_support):
                continue
            current.pop(index)
            break
        else:
            break
    return current


def abstract_points(
    kb: ProcedureKnowledgeBase, observations: np.ndarray, nodes: dict[str, np.ndarray],
    components: Components,
) -> list[int]:
    """J̄_τ of a task query whose nodes are already canonicalized."""
    return consolidate(kb, observations, nodes, decision_points(kb, nodes), components)
