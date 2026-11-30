"""SR: skill retrieval, the per-waypoint one-hop comparison method.

The task spec is followed as a route of observations. Each step a goal rule picks the
route frames to aim at (:mod:`._goals`; by default a monotone pointer moves just past
the route frame nearest the current observation). SR then retrieves the single skill
whose stored effect deltas best match the hop from the observation to a goal frame,
averaged over views, and keeps the best-scoring goal. It has no sequence model.
"""
from __future__ import annotations

import numpy as np

from ...specs import ProcedureSpec, TaskSpec
from ._goals import goal_rule_class, make_goal_rule
from ._retrieval import EMPTY_HOP, Materialized, SkillDeltaIndex, fit_width


class _SRPlan:
    def __init__(self, method: "SR", route: np.ndarray) -> None:
        self._method = method
        self._route = route
        self._goals = make_goal_rule(method.goal_rule, route, options=method.goal_options)
        self._last_chain: list[str] = []

    def predict(self, observation: np.ndarray) -> str:
        m = self._method
        q = fit_width(observation, int(self._route.shape[1]))
        best = None
        for goal_idx in self._goals.candidates(q):  # the earlier candidate wins ties
            hop = m.index.one_hop(q, self._route[goal_idx], m.topk)
            if best is None or hop.score < best.score:
                best = hop
        best = best or EMPTY_HOP
        self._last_chain = list(best.chain)
        return "noop" if best.label is None else str(best.label)

    def observe(self, observation: np.ndarray) -> None:
        return None

    def info(self) -> dict:
        return {"chain": list(self._last_chain), "target_idx": int(getattr(self._goals, "pointer", -1))}


class SR:
    """Skill retrieval over the procedure spec.

    Options: ``candidate_topk`` (per-view nearest delta rows admitted as candidates,
    ``<= 0`` admits all skills), ``goal_rule`` and ``goal_options`` (the route frames
    aimed at each step, default ``"next"``, see :mod:`._goals`) and ``nn_backend``
    (``"numpy"``, ``"faiss"``, or ``"auto"``: ``"faiss"`` if installed, else ``"numpy"``;
    all three give the same decisions on the paper's sensor configurations).
    """

    def __init__(self, procedure: ProcedureSpec, *, candidate_topk: int = 50,
                 goal_rule: str = "next", goal_options: dict | None = None,
                 nn_backend: str = "auto") -> None:
        self.index = SkillDeltaIndex(procedure, nn_backend=nn_backend)
        self.topk = int(candidate_topk)
        self.goal_rule = goal_rule
        self.goal_options = dict(goal_options or {})
        goal_rule_class(goal_rule)  # validate the option at construction

    def materialize(self, task: TaskSpec) -> Materialized:
        route = task.observations
        return Materialized(lambda: _SRPlan(self, route))
