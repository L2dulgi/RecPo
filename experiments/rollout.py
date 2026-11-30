"""Closed-loop episodes and their metrics.

An episode executes at most ``MAX_HORIZON`` predicted skills. Ordered completion (OC)
is the longest prefix of executed primitives that matches the target sequence, frozen
at the first mismatch, divided by the target length. For ``sub_sr`` and ``full_task``,
Kitchen supplies the target objects still remaining after the first action. An object
completed on that action is excluded from both the achieved count and the target count.

``predict_ms`` sums the wall-clock time spent inside ``plan.predict`` over the episode.

The episode seed is ``seed * 10000 + rollout``. The first episode of a cell configures
the task. Later episodes reseed it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .client import KitchenClient, skill_id

MAX_HORIZON = 12


@dataclass
class Episode:
    ordered_completion: float
    prefix: int
    subtask_success: float
    full_task: bool
    predict_calls: int
    predict_ms: float
    info: dict


def _achieved(info: dict) -> dict[str, bool]:
    goal = info.get("achieved_goal")
    return {k: bool(v) for k, v in goal.items()} if isinstance(goal, dict) else {}


def _target_subtasks(info: dict) -> list[str]:
    remaining = info.get("tasks_remaining")
    if not isinstance(remaining, list):
        return list(_achieved(info))
    out: list[str] = []
    for entry in remaining:
        name = str(entry.get("object") or entry.get("name")) if isinstance(entry, dict) else str(entry)
        if name and name not in out:
            out.append(name)
    return out


class CellRunner:
    """Runs the episodes of one cell against one connection."""

    def __init__(self, client: KitchenClient, env_task: dict) -> None:
        self.client = client
        self.env_task = env_task
        labels = [e["object"] for e in env_task["task"]["sequence"]]
        self.target = [skill_id(o) or f"__unmappable__{o}" for o in labels]
        self._configured = False

    def episode(self, plan, *, seed: int, rollout: int) -> Episode:
        effective = int(seed) * 10000 + int(rollout)
        if self._configured:
            observation = self.client.reseed(effective)
        else:
            observation = self.client.start(self.env_task, effective)
            self._configured = True
        executed: list[str] = []
        subtasks: list[str] = []
        achieved: list[str] = []
        previous: dict[str, bool] = {}
        calls = 0
        predict_s = 0.0
        for _ in range(MAX_HORIZON):
            started = time.perf_counter()
            label = plan.predict(observation)
            predict_s += time.perf_counter() - started
            label = str(label)
            calls += 1
            primitive = skill_id(label) or "noop"
            executed.append(primitive)
            step = self.client.step(primitive)
            plan.observe(step.observation)
            if not subtasks:
                subtasks = _target_subtasks(step.info)
            current = _achieved(step.info)
            for name, value in current.items():
                if value and not previous.get(name, False) and name in subtasks and name not in achieved:
                    achieved.append(name)
            previous = current
            if step.done:
                break
            observation = step.observation
        self.client.reset()
        prefix = 0
        for primitive in executed:
            if prefix >= len(self.target) or primitive != self.target[prefix]:
                break
            prefix += 1
        return Episode(
            ordered_completion=prefix / len(self.target) if self.target else 0.0,
            prefix=prefix,
            subtask_success=len(achieved) / len(subtasks) if subtasks else 0.0,
            full_task=bool(subtasks) and set(achieved) == set(subtasks),
            predict_calls=calls,
            predict_ms=predict_s * 1000.0,
            info=plan.info(),
        )
