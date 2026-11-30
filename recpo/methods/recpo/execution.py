"""Segment-gated execution of a materialized chain.

    chain ω̂_1:L ........... emitted one skill per environment step, in chain order
    gate at position p .... after the chain skills before p are executed, canonicalize the
                            observation under the gated views and compare to the targets
    ├── pass ............... advance to the next segment
    └── fail ............... rematerialize the gated segment from the observation, emit
                             that binding, check again; after ``MAX_REBINDS`` advance anyway

Gate points. Each chain skill belongs to the segment that first bound it (earliest
binding). The covering order may move a skill ahead of or behind its segment, so segment
h is complete once every skill owned by segments 1..h has been emitted: its gate position
is one past the last such skill in the chain. Positions are monotone in h. Segments
whose positions coincide (a segment that binds only skills an earlier segment owns, or
one overtaken by the reorder) share one gate. That gate checks the union of their active
views against the nodes of the query point that ends the last of them, the state the
chain must reach there, and rematerializes the merged span alone. Segments with an empty
binding emit nothing and are not gated, as in open-loop execution.

Gated views. By default a gate checks only the skill-bearing views among V_h, the views
whose node changes mark decision points (``decision_points``). A view no skill is
dominant on, such as the robot's own configuration, changes node with every skill and
lands wherever the motion ends, so its query node is not a transition the chain must
reproduce. A gate left with no skill-bearing view passes. ``views=None`` checks all of V_h.

When every gate passes, the emitted sequence is the open-loop chain. A skill that a
rematerialization emitted is skipped when the chain reaches it again.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .materialization import Materialization
from .procedure_kb import ProcedureKnowledgeBase

MAX_REBINDS = 1


@dataclass(frozen=True)
class Gate:
    position: int  # chain cursor at which the gate is checked
    segments: tuple[int, ...]  # gated segment indices h
    goal: int  # query index j_{h+1} that ends the last gated segment
    targets: dict[str, int]  # c_v(q_goal) for v in the union of the gated V_h


def gate_points(
    materialization: Materialization, views: frozenset[str] | None = None,
) -> tuple[Gate, ...]:
    """The gates of a chain, in position order, checking ``views`` ∩ V_h (see the module
    docstring); all of V_h when ``views`` is None."""
    last: dict[int, int] = {}
    for index, owner in enumerate(materialization.owners):
        last[owner] = index
    groups: dict[int, list[int]] = {}
    complete = 0
    for h, bound in enumerate(materialization.segments):
        if h in last:
            complete = max(complete, last[h] + 1)
        if bound.binding:
            groups.setdefault(complete, []).append(h)
    gates = []
    for position, members in sorted(groups.items()):
        goal = materialization.segments[members[-1]].segment.end
        gated = [view for view in materialization.nodes
                 if (views is None or view in views)
                 and any(view in materialization.segments[h].segment.active_views for h in members)]
        targets = {view: int(materialization.nodes[view][goal]) for view in gated}
        gates.append(Gate(position, tuple(members), goal, targets))
    return tuple(gates)


def reached(kb: ProcedureKnowledgeBase, observation: np.ndarray, gate: Gate) -> bool:
    """Whether every gated view canonicalizes the observation to its target node."""
    row = np.asarray(observation, dtype=np.float32)[None, :]
    return all(int(kb.graphs[view].canonicalize(row)[0]) == node
               for view, node in gate.targets.items())


Rebinder = Callable[[np.ndarray, np.ndarray], Sequence[str]]


class GatedPlan:
    """The chain, gated per segment; rematerializations go through ``rebind``."""

    def __init__(self, chain: Sequence[str], gates: Sequence[Gate], kb: ProcedureKnowledgeBase,
                 query: np.ndarray, rebind: Rebinder, *, max_rebinds: int = MAX_REBINDS) -> None:
        self._chain = list(chain)
        self._gates = list(gates)
        self._kb = kb
        self._query = query
        self._rebind = rebind
        self._max_rebinds = int(max_rebinds)
        self._cursor = 0
        self._gate = 0  # next gate to check
        self._attempts = 0  # rematerializations at the current gate
        self._pending: list[str] = []  # the current rematerialized binding
        self._rebound: set[str] = set()  # skills emitted by any rematerialization
        self.n_gate_checks = 0
        self.n_gate_failures = 0
        self.n_replans = 0
        self.replan_ms: list[float] = []

    def predict(self, observation: np.ndarray) -> str:
        while True:
            if self._pending:
                skill = self._pending.pop(0)
                self._rebound.add(skill)
                return skill
            if self._gate < len(self._gates) and self._gates[self._gate].position <= self._cursor:
                self._check(observation)
                continue
            if self._cursor >= len(self._chain):
                return "noop"
            skill = self._chain[self._cursor]
            self._cursor += 1
            if skill not in self._rebound:
                return skill

    def _check(self, observation: np.ndarray) -> None:
        """Pass or exhaust the current gate, or queue its rematerialized binding."""
        gate = self._gates[self._gate]
        self.n_gate_checks += 1
        if reached(self._kb, observation, gate):
            self._advance()
            return
        self.n_gate_failures += 1
        if self._attempts >= self._max_rebinds:
            self._advance()
            return
        self._attempts += 1
        started = time.perf_counter()
        binding = list(self._rebind(np.asarray(observation, dtype=np.float32),
                                    self._query[gate.goal]))
        self.replan_ms.append((time.perf_counter() - started) * 1000.0)
        self.n_replans += 1
        if not binding:
            self._advance()
        self._pending = binding

    def _advance(self) -> None:
        self._gate += 1
        self._attempts = 0

    def observe(self, observation: np.ndarray) -> None:
        pass

    def info(self) -> dict:
        total = float(sum(self.replan_ms))
        return {"n_replans": self.n_replans, "replan_total_ms": total,
                "replan_mean_ms": total / self.n_replans if self.n_replans else 0.0,
                "n_gate_checks": self.n_gate_checks, "n_gate_failures": self.n_gate_failures}
