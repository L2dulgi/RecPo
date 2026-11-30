"""Path operator Path_1h: order Ω⁰_h by approximately minimizing the path cost

    C_h = d(q_a, μ^s_ω1) + Σ_l d(μ^e_ωl, μ^s_ωl+1) + d(μ^e_ωL, q_b),

with d the L2 distance on the active-view projection. A bidirectional beam expands
prefixes from q_a and suffixes from q_b and joins disjoint halves that cover Ω⁰_h.
Ties fall to candidate order. When no join covers Ω⁰_h, a greedy walk orders it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

_GREEDY_TERMINAL_WEIGHT = 0.25


@dataclass(frozen=True)
class Candidate:
    skill: str
    support: float  # ρ_h(ω)
    initiation: np.ndarray  # μ^s_ω
    termination: np.ndarray  # μ^e_ω


def _distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.linalg.norm((a - b) * mask))


def _greedy_order(
    candidates: Sequence[Candidate], source: np.ndarray, sink: np.ndarray, mask: np.ndarray
) -> list[int]:
    """Walk to the candidate minimizing d(cursor, μ^s) + 0.25·d(μ^e, q_b); higher ρ breaks ties."""
    remaining = set(range(len(candidates)))
    order: list[int] = []
    cursor = source
    while remaining:
        best = min(
            remaining,
            key=lambda i: (
                _distance(cursor, candidates[i].initiation, mask)
                + _GREEDY_TERMINAL_WEIGHT * _distance(candidates[i].termination, sink, mask),
                -candidates[i].support,
            ),
        )
        order.append(best)
        remaining.remove(best)
        cursor = candidates[best].termination
    return order


def _beam_order(
    candidates: Sequence[Candidate], source: np.ndarray, sink: np.ndarray, mask: np.ndarray,
    beam_width: int,
) -> list[int]:
    n = len(candidates)
    starts = [c.initiation for c in candidates]
    ends = [c.termination for c in candidates]
    from_source = [_distance(source, starts[j], mask) for j in range(n)]
    to_sink = [_distance(ends[j], sink, mask) for j in range(n)]
    link = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                link[i, j] = _distance(ends[i], starts[j], mask)

    def prune(level):
        level.sort(key=lambda state: state[0])
        return level[:beam_width]

    # States are (cost, covered bitmask, boundary index, path).
    prefix_len = (n + 1) // 2
    suffix_len = n - prefix_len
    prefixes = prune([(from_source[j], 1 << j, j, (j,)) for j in range(n)])
    for _ in range(prefix_len - 1):
        prefixes = prune([
            (cost + float(link[last, j]), covered | 1 << j, j, path + (j,))
            for cost, covered, last, path in prefixes
            for j in range(n) if not covered & 1 << j
        ])
    suffixes = prune([(to_sink[j], 1 << j, j, (j,)) for j in range(n)])
    for _ in range(suffix_len - 1):
        suffixes = prune([
            (cost + float(link[m, first]), covered | 1 << m, m, (m,) + path)
            for cost, covered, first, path in suffixes
            for m in range(n) if not covered & 1 << m
        ])

    full = (1 << n) - 1
    best_cost, best_path = float("inf"), None
    for p_cost, p_covered, last, p_path in prefixes:
        for s_cost, s_covered, first, s_path in suffixes:
            if p_covered & s_covered or (p_covered | s_covered) != full:
                continue
            total = p_cost + float(link[last, first]) + s_cost
            if total < best_cost:
                best_cost, best_path = total, p_path + s_path
    if best_path is None:
        return _greedy_order(candidates, source, sink, mask)
    return list(best_path)


def order_candidates(
    candidates: Sequence[Candidate], source: np.ndarray, sink: np.ndarray, mask: np.ndarray,
    *, beam_width: int,
) -> tuple[str, ...]:
    """ω̂_{h,1:L_h} with L_h = |Ω⁰_h|."""
    if len(candidates) <= 1:
        return tuple(c.skill for c in candidates)
    order = _beam_order(candidates, source, sink, mask, max(int(beam_width), 1))
    return tuple(candidates[i].skill for i in order)


def order_by_support(candidates: Sequence[Candidate]) -> tuple[str, ...]:
    """Local alternative to the path operator: descending ρ, ties by skill label."""
    return tuple(c.skill for c in sorted(candidates, key=lambda c: (-c.support, c.skill)))
