"""SC (skill chaining): a build-time chain of skills bound by endpoint geometry.

SC receives only the task-spec observations. It first applies RecPo's task-query
abstraction with the same criteria on its own evidence, then per adjacent pair of the
remaining rows (a segment):

1. Mark both observations against every view graph. The views whose node changed are
   the segment's active views; their projection union is its active indicator.
2. Candidates are the skills with a positive empirical effect E(v, n, ω) at an active
   view's start node.
3. A candidate survives when its dominant predictive view is active and its
   initiation-to-termination centroid motion has positive masked cosine with the
   observed segment motion.
4. Survivors are ordered by a bidirectional beam (width 8) over centroid path costs
   anchor → start(ω₁) → end(ω₁) → start(ω₂) … → target, with a greedy fallback.
5. Each survivor becomes one chain slot. An adjacent repeat of the same skill is merged
   unless the skill nearly returns to its initiation centroid in the two slots' active
   subspace.

The plan is open loop: one chain skill per ``predict``, then ``"noop"``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ...utils.clustering import ClusteringSpec
from ...specs import ProcedureSpec, TaskSpec
from ._view_graphs import ViewGraphEvidence, build_view_graph_evidence
from ..recpo.materialization import Components, abstract_points

_BEAM_WIDTH = 8
_COS_EPS = 1e-6  # a masked motion below this norm has no direction
_REPEAT_TOL = 0.05  # a repeated skill is kept when ‖end − start‖ on the active dims ≤ this
_GREEDY_TERMINAL_WEIGHT = 0.25
_ABSTRACTION = Components(compatibility="signature", support_threshold=0.10)  # as RecPo


def _masked_l2(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.linalg.norm((a - b) * mask))


def _masked_cos(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    wa, wb = a * mask, b * mask
    na, nb = float(np.linalg.norm(wa)), float(np.linalg.norm(wb))
    if na < _COS_EPS or nb < _COS_EPS:
        return 0.0
    return float(np.dot(wa, wb) / (na * nb))


@dataclass(frozen=True)
class _Candidate:
    skill: str
    start: np.ndarray  # (D,) f32 initiation centroid
    end: np.ndarray  # (D,) f32 termination centroid
    cos: float  # masked cosine with the observed segment motion


@dataclass(frozen=True)
class _Slot:
    skill: str
    active: np.ndarray  # (D,) bool active indicator of the slot's segment


def _greedy_order(cands, anchor, target, mask) -> tuple[int, ...]:
    remaining, order, cursor = set(range(len(cands))), [], anchor
    while remaining:
        best = min(remaining, key=lambda i: (
            _masked_l2(cursor, cands[i].start, mask)
            + _GREEDY_TERMINAL_WEIGHT * _masked_l2(cands[i].end, target, mask),
            -cands[i].cos,
        ))
        order.append(best)
        remaining.remove(best)
        cursor = cands[best].end
    return tuple(order)


def _beam_order(cands, anchor, target, mask) -> tuple[int, ...]:
    """Bidirectional beam over Hamiltonian paths; stable sorts keep index order on ties."""
    n = len(cands)
    starts = np.stack([c.start for c in cands])
    ends = np.stack([c.end for c in cands])
    a2s = [_masked_l2(anchor, starts[j], mask) for j in range(n)]
    e2t = [_masked_l2(ends[j], target, mask) for j in range(n)]
    e2s = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                e2s[i, j] = _masked_l2(ends[i], starts[j], mask)

    half_fw = (n + 1) // 2
    half_bw = n - half_fw  # ≥ 1 for n ≥ 2
    # Forward partial paths (cost, used, last, path) from the anchor.
    fw = sorted(((a2s[j], 1 << j, j, (j,)) for j in range(n)), key=lambda s: s[0])[:_BEAM_WIDTH]
    for _ in range(half_fw - 1):
        fw = sorted(((cost + float(e2s[last, j]), used | 1 << j, j, path + (j,))
                     for cost, used, last, path in fw
                     for j in range(n) if not used & 1 << j),
                    key=lambda s: s[0])[:_BEAM_WIDTH]
    # Backward partial suffixes (cost, used, first, path) into the target.
    bw = sorted(((e2t[j], 1 << j, j, (j,)) for j in range(n)), key=lambda s: s[0])[:_BEAM_WIDTH]
    for _ in range(half_bw - 1):
        bw = sorted(((cost + float(e2s[m, first]), used | 1 << m, m, (m,) + path)
                     for cost, used, first, path in bw
                     for m in range(n) if not used & 1 << m),
                    key=lambda s: s[0])[:_BEAM_WIDTH]

    full = (1 << n) - 1
    best_total, best_path = float("inf"), None
    for fw_cost, fw_used, last, fw_path in fw:
        for bw_cost, bw_used, first, bw_path in bw:
            if fw_used & bw_used or (fw_used | bw_used) != full:
                continue
            total = fw_cost + float(e2s[last, first]) + bw_cost
            if total < best_total:
                best_total, best_path = total, fw_path + bw_path
    if best_path is None:
        return _greedy_order(cands, anchor, target, mask)
    return best_path


def _materialize(evidence: ViewGraphEvidence, query: np.ndarray) -> list[_Slot]:
    keys = list(evidence.graphs)
    nodes = {key: evidence.graphs[key].canonicalize(query) for key in keys}
    points = abstract_points(evidence, query, nodes, _ABSTRACTION)
    query = query[points]
    nodes = {key: row[points] for key, row in nodes.items()}
    slots: list[_Slot] = []
    for t in range(len(query) - 1):
        active_views = [key for key in keys if nodes[key][t] != nodes[key][t + 1]]
        active = np.zeros(query.shape[1], dtype=bool)
        for key in active_views:
            active |= evidence.masks[key]
        mask = active.astype(np.float32)
        candidates = sorted({skill for key in active_views
                             for skill in evidence.effects.get((key, int(nodes[key][t])), ())})

        anchor, target = query[t], query[t + 1]
        survivors: list[_Candidate] = []
        for skill in candidates:
            view, weight = evidence.dominant_view(skill)
            if float(weight) <= 0.0 or view not in active_views:
                continue
            start, end = evidence.centroids[skill]
            cos = _masked_cos(target - anchor, end - start, mask)
            if cos > 0.0:
                survivors.append(_Candidate(skill, start, end, cos))
        if len(survivors) > 1:
            survivors = [survivors[i] for i in _beam_order(survivors, anchor, target, mask)]

        for cand in survivors:
            slot = _Slot(cand.skill, active)
            if slots and slots[-1].skill == cand.skill and _redundant(evidence, slots[-1], slot):
                continue
            slots.append(slot)
    return slots


def _redundant(evidence: ViewGraphEvidence, prev: _Slot, cur: _Slot) -> bool:
    """An adjacent repeat merges unless the skill nearly returns to its initiation."""
    mask = (prev.active | cur.active).astype(np.float32)
    if not mask.any():
        return True
    start, end = evidence.centroids[cur.skill]
    return _masked_l2(end, start, mask) > _REPEAT_TOL


class _ChainPlan:
    def __init__(self, chain: tuple[str, ...]) -> None:
        self._chain = chain
        self._cursor = 0

    def predict(self, observation: np.ndarray) -> str:
        if self._cursor >= len(self._chain):
            return "noop"
        self._cursor += 1
        return self._chain[self._cursor - 1]

    def observe(self, observation: np.ndarray) -> None:
        return None

    def info(self) -> dict:
        return {"chain": list(self._chain), "chain_len": len(self._chain)}


@dataclass(frozen=True)
class SCMaterialized:
    chain: tuple[str, ...]
    build_ms: float  # task-query abstraction and materialization

    @property
    def chain_len(self) -> int:
        return len(self.chain)

    def new_plan(self) -> _ChainPlan:
        return _ChainPlan(self.chain)


class SC:
    """Skill chaining.

    ``materialize`` first abstracts the task demonstration with RecPo's task-query
    abstraction and the same criteria (signature compatibility, support gate 0.10), run on
    SC's own evidence, so both methods read the query the same way.
    ``graph_clustering`` selects the endpoint partition (default DBSCAN). ``nn_backend``
    (:mod:`recpo.utils.nearest`) serves canonicalization and any clustering neighbor graph.
    """

    def __init__(
        self, procedure: ProcedureSpec, *,
        graph_clustering: ClusteringSpec | Mapping[str, object] | str | None = None,
        nn_backend: str = "auto",
    ) -> None:
        self.evidence = build_view_graph_evidence(
            procedure, ClusteringSpec.parse(graph_clustering), nn_backend)

    def materialize(self, task: TaskSpec) -> SCMaterialized:
        t0 = time.perf_counter()
        obs = np.asarray(task.observations, dtype=np.float32)
        chain = tuple(slot.skill for slot in _materialize(self.evidence, obs))
        return SCMaterialized(chain, (time.perf_counter() - t0) * 1000.0)
