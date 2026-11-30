"""SSR: skill-sequence retrieval with receding-horizon replanning.

SSR follows the task spec as a route of observations, like SR. Each step it
scores the goal frames of its goal rule (:mod:`._goals`; by default a window of the
next route frames). For each frame it runs a beam search over
chains of stored skill-effect prototypes toward that frame, with a start-feasibility
term for the first skill and a skill-order transition cost between consecutive skills.
It executes the first skill of the best chain over the goals and replans next step.
"""
from __future__ import annotations

import numpy as np

from ...specs import ProcedureSpec, TaskSpec
from ._goals import goal_rule_class, make_goal_rule
from ._retrieval import Materialized, SkillDeltaIndex, fit_width


class _SSRPlan:
    def __init__(self, method: "SSR", route: np.ndarray) -> None:
        self._method = method
        self._route = route
        self._goals = make_goal_rule(method.goal_rule, route, window=method.window,
                                     options=method.goal_options)
        self._last_chain: list[str] = []

    def predict(self, observation: np.ndarray) -> str:
        m = self._method
        q = fit_width(observation, int(self._route.shape[1]))
        goals = self._goals.candidates(q)
        # The start term depends only on the observation; it is shared by the goals.
        starts = (m.index.start_distances(q) if m.search["first_start_weight"] > 0.0
                  else None)
        best = None
        for goal_idx in goals:  # the earlier candidate wins ties
            hop = m.index.sequence(q, self._route[goal_idx], **m.search,
                                   start_distances=starts)
            if best is None or hop.score < best.score:
                best = hop
        self._last_chain = list(best.chain)
        return "noop" if best.label is None else str(best.label)

    def observe(self, observation: np.ndarray) -> None:
        return None

    def info(self) -> dict:
        return {"chain": list(self._last_chain), "floor_idx": int(getattr(self._goals, "pointer", -1))}


class SSR:
    """Skill-sequence retrieval over the procedure spec.

    Options: ``candidate_topk`` (as in SR), ``max_depth`` (chain length),
    ``beam_width``, ``prototypes_per_skill``, ``first_start_weight``,
    ``transition_weight``, ``window`` (route frames scored per step under ``goal_rule``
    ``"next"``), ``goal_rule`` and ``goal_options`` (as in SR), and ``nn_backend`` (as in SR).
    """

    def __init__(
        self,
        procedure: ProcedureSpec,
        *,
        candidate_topk: int = 50,
        max_depth: int = 3,
        beam_width: int = 16,
        prototypes_per_skill: int = 3,
        first_start_weight: float = 0.2,
        transition_weight: float = 0.2,
        window: int = 3,
        goal_rule: str = "next",
        goal_options: dict | None = None,
        nn_backend: str = "auto",
    ) -> None:
        self.index = SkillDeltaIndex(procedure, nn_backend=nn_backend)
        self.index.transition()  # procedure-only, built once offline
        self.window = max(1, int(window))
        self.goal_rule = goal_rule
        self.goal_options = dict(goal_options or {})
        goal_rule_class(goal_rule)  # validate the option at construction
        self.search = dict(
            topk=int(candidate_topk),
            max_depth=int(max_depth),
            beam_width=int(beam_width),
            prototypes_per_skill=int(prototypes_per_skill),
            first_start_weight=float(first_start_weight),
            transition_weight=float(transition_weight),
        )

    def materialize(self, task: TaskSpec) -> Materialized:
        route = task.observations
        return Materialized(lambda: _SSRPlan(self, route))
