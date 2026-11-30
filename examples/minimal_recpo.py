"""RecPo on a toy domain, without the Kitchen simulator or a GPU.

Three switches a, b, c each own one observation dimension. A skill flips its switch
from 0 to 1. Demonstrations execute the skills in different orders. Each switch is a
supplied view. The task spec is two sparse observations: all switches off, then all on.

    python examples/minimal_recpo.py
"""
from __future__ import annotations

import itertools

import numpy as np

from recpo.specs import Demonstration, ProcedureSpec, TaskSpec, View
from recpo.methods.recpo import RecPo

SKILLS = ("a", "b", "c")
STEPS_PER_SKILL = 5


def demonstration(order: tuple[str, ...], rng: np.random.Generator) -> Demonstration:
    state = np.zeros(len(SKILLS), dtype=np.float32)
    observations, labels = [], []
    for skill in order:
        dim = SKILLS.index(skill)
        for step in range(STEPS_PER_SKILL):
            state[dim] = step / (STEPS_PER_SKILL - 1)
            observations.append(state + rng.normal(0.0, 0.01, size=state.shape))
            labels.append(skill)
    return Demonstration(np.asarray(observations, dtype=np.float32), tuple(labels))


def main() -> None:
    rng = np.random.default_rng(0)
    # Procedure spec: what can be done. Two orders are left out of the demonstrations.
    orders = list(itertools.permutations(SKILLS))[:4]
    demos = tuple(demonstration(o, rng) for o in orders for _ in range(10))
    # Views are opaque keys with observation dimensions. RecPo never parses the key.
    views = tuple(View(f"view_{i}", np.array([i])) for i in range(len(SKILLS)))
    procedure = ProcedureSpec(demos, views)

    method = RecPo(procedure, graph_clustering={"name": "epsilon_connectivity", "eps": 0.2})
    # Task: what should be done, given only as sparse observations.
    task = TaskSpec(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32))
    materialized = method.materialize(task)
    print("materialized chain:", list(materialized.chain))

    plan = materialized.new_plan()  # one executor per episode
    observation = task.observations[0]
    while (skill := plan.predict(observation)) != "noop":
        observation = observation.copy()
        observation[SKILLS.index(skill)] = 1.0  # stand-in for executing the skill
        plan.observe(observation)
    print("final observation:", observation)


if __name__ == "__main__":
    main()
