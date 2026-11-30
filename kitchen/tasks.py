"""Kitchen objects, their goal configurations, and ordered evaluation tasks.

An object is a slice of the 30-dimensional joint configuration. A forward
step of a task is complete when the observed slice lies within
``BONUS_THRESH`` (Euclidean) of the object's goal. A reverse step targets the
slice's value in the initial configuration instead. Steps complete in order:
a step counts only when every earlier remaining step is also complete.
"""
from __future__ import annotations

import numpy as np

# Joint indices and goal values. The first seven entries are D4RL's
# (kitchen_envs.py). The two right-side burners extend the catalogue.
OBJECT_QPOS: dict[str, np.ndarray] = {
    "bottom burner": np.array([11, 12]),
    "top burner": np.array([15, 16]),
    "light switch": np.array([17, 18]),
    "slide cabinet": np.array([19]),
    "hinge cabinet": np.array([20, 21]),
    "microwave": np.array([22]),
    "kettle": np.array([23, 24, 25, 26, 27, 28, 29]),
    "right bottom burner": np.array([9, 10]),
    "right top burner": np.array([13, 14]),
}
OBJECT_GOALS: dict[str, np.ndarray] = {
    "bottom burner": np.array([-0.88, -0.01]),
    "top burner": np.array([-0.92, -0.01]),
    "light switch": np.array([-0.69, -0.05]),
    "slide cabinet": np.array([0.37]),
    "hinge cabinet": np.array([0., 1.45]),
    "microwave": np.array([-0.75]),
    "kettle": np.array([-0.23, 0.75, 1.62, 0.99, 0., 0., -0.06]),
    "right bottom burner": np.array([-0.88, -0.01]),
    "right top burner": np.array([-0.92, -0.01]),
}
BONUS_THRESH = 0.3

# Catalogue order used for the goal vector and for ``set_state``.
OBJECTS: list[str] = [
    "bottom burner", "top burner", "light switch",
    "right bottom burner", "right top burner",
    "slide cabinet", "hinge cabinet", "microwave", "kettle",
]
DIRECTIONS = ("forward", "reverse")


def goal_vector() -> np.ndarray:
    """30-dimensional goal appended to every observation (all objects)."""
    goal = np.zeros(30)
    for obj in OBJECTS:
        goal[OBJECT_QPOS[obj]] = OBJECT_GOALS[obj]
    return goal


class KitchenXLTask:
    """Ordered sequence of ``{"object", "direction"}`` steps.

    A plain object name stands for a forward step. The class name appears in
    the server's configuration reply through ``repr``.
    """

    def __init__(self, sequence, name: str | None = None):
        steps: list[dict] = []
        for raw in sequence:
            if isinstance(raw, str):
                step = {"object": raw, "direction": "forward"}
            elif isinstance(raw, dict):
                step = {"object": raw["object"],
                        "direction": raw.get("direction", "forward")}
            else:
                raise TypeError(
                    f"sequence entry must be str or dict, got {type(raw)}")
            if step["object"] not in OBJECT_QPOS:
                raise ValueError(f"unknown object {step['object']!r}")
            if step["direction"] not in DIRECTIONS:
                raise ValueError(
                    f"direction for {step['object']!r} must be in "
                    f"{DIRECTIONS}, got {step['direction']!r}")
            steps.append(step)
        self.steps = steps
        self.name = name or "task"

    @classmethod
    def from_dict(cls, d: dict) -> "KitchenXLTask":
        """Build a task from ``{"sequence": [...], "name": ...}``.

        Per-object initial-state modes and step-time events belong to the
        physics-stepping evaluation and are rejected here.
        """
        for key in ("init_state", "events"):
            if d.get(key):
                raise ValueError(f"task field {key!r} is not supported")
        return cls(sequence=d["sequence"], name=d.get("name"))

    @property
    def subtasks(self) -> list[str]:
        return [s["object"] for s in self.steps]

    def __repr__(self):
        descr = " -> ".join(
            s["object"] if s["direction"] == "forward"
            else f"{s['object']}({s['direction']})"
            for s in self.steps
        )
        return f"KitchenXLTask[{self.name}]({descr})"
