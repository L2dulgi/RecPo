"""Skill-level Kitchen environment and its multi-environment wrapper.

One environment step executes one skill (:mod:`kitchen.skills`) and then
observes. The observation is the 60-dimensional vector of
:meth:`kitchen.sim.KitchenScene.get_obs`: noisy joint positions followed by the
goal vector. Task progress (:mod:`kitchen.tasks`) is evaluated on that noisy
observation. The reward of a step is the number of task steps it completed,
and the episode is done when no task step remains.

Randomness: ``seed + i`` seeds environment ``i``'s skill generator (success
draw, object endpoint noise, pose sampling). Sensor noise uses a separate,
unseeded generator per scene.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from kitchen.errors import OntologyError, UnknownSkillError
from kitchen.noise import BoundedObjectNoise, make_noise
from kitchen.pools import RobotQposPool
from kitchen.sim import KitchenScene
from kitchen.skills import SkillSpec, TeleportTransition, load_registry
from kitchen.tasks import (
    BONUS_THRESH, OBJECT_GOALS, OBJECT_QPOS, OBJECTS, KitchenXLTask,
)


def _remaining_view(tasks_to_complete) -> list[dict]:
    return [dict(s) if isinstance(s, dict)
            else {"object": s, "direction": "forward"}
            for s in tasks_to_complete]


class SkillEnv:
    """One Kitchen scene bound to one ordered task."""

    def __init__(self, task: KitchenXLTask,
                 registry: Mapping[str, SkillSpec],
                 transition: TeleportTransition, seed: int):
        self.scene = KitchenScene()
        self.task = task
        self.registry = registry
        self.transition = transition
        self.rng = np.random.default_rng(seed)
        self.tasks_to_complete: list = []
        self.skill_history: list[str] = []
        self._step_count = 0
        self.reset_model()

    def reset_model(self) -> np.ndarray:
        qpos = self.scene.init_qpos
        noise = self.transition.noise
        if isinstance(noise, BoundedObjectNoise):
            qpos = qpos.copy()
            for obj, idx in OBJECT_QPOS.items():
                qpos[idx] = noise.sample(obj, qpos[idx], self.rng, model=self.scene.physics.model)
        obs = self.scene.reset(qpos)
        self.tasks_to_complete = [dict(s) for s in self.task.steps]
        self.skill_history.clear()
        self._step_count = 0
        return obs

    def set_state(self, state_vector) -> np.ndarray:
        """Write a state. Task tracking then holds plain object names.

        Plain names are never completed (see :meth:`_progress`), so after
        ``set_state`` rewards stay zero and the episode does not end until the
        next reset.
        """
        obs = self.scene.set_state(state_vector)
        self.tasks_to_complete = list(OBJECTS)
        return obs

    # -- step --------------------------------------------------------------
    def step_skill(self, skill_id: str):
        spec = self.registry.get(skill_id)
        if spec is None:
            return self._error_return(
                UnknownSkillError(f"unknown skill {skill_id!r}"))
        try:
            if spec.kind == "composite":
                obs, reward, done, info, success = self._run_composite(spec)
            else:
                obs, reward, done, info, success = self._run_one(spec)
        except OntologyError as e:
            return self._error_return(e)
        if success:
            self.skill_history.append(skill_id)
        self._step_count += 1
        return obs, float(reward), bool(done), info

    def _run_one(self, spec: SkillSpec):
        result = self.transition.apply(self.scene, spec, self.rng)
        self.scene.qpos[:] = result.new_qpos
        self.scene.physics.forward()
        obs = self.scene.get_obs()
        reward = self._progress()
        done = not self.tasks_to_complete
        info = self._build_info(spec, result)
        return obs, reward, done, info, bool(result.success)

    def _run_composite(self, spec: SkillSpec):
        sub_steps = []
        obs, done, info = None, False, None
        total_reward = 0.0
        success = True
        for child_id in spec.composes:
            obs, r, done, info, ok = self._run_one(self.registry[child_id])
            sub_steps.append({
                "skill_id": child_id,
                "skill_success": bool(ok),
                "reward": float(r),
                "done": bool(done),
                "achieved_goal": dict(info.get("achieved_goal", {})),
                "obj_noise": info.get("obj_noise"),
                "qpos": self.scene.qpos[:30].copy(),
            })
            total_reward += float(r)
            success = success and bool(ok)
            if done:
                break
        info = {
            "skill_id": spec.id,
            "skill_success": success,
            "composed_of": list(spec.composes),
            "sub_steps": sub_steps,
            "achieved_goal": dict(info.get("achieved_goal", {})) if info else {},
            "skill_history": list(self.skill_history),
            "tasks_remaining": _remaining_view(self.tasks_to_complete),
            "trajectory_len": 0,
            "obj_noise": None,
            "step_count": self._step_count,
            "error": None,
        }
        return obs, total_reward, bool(done), info, success

    def _progress(self) -> float:
        """Pop the completed prefix of the remaining task steps; return its size."""
        if not self.tasks_to_complete or isinstance(
                self.tasks_to_complete[0], str):
            return 0.0
        obj_qp = self.scene.obs_dict["obj_qp"]
        completions = []
        prefix_complete = True
        for step in self.tasks_to_complete:
            idx = OBJECT_QPOS[step["object"]]
            if step["direction"] == "reverse":
                target = self.scene.init_qpos[idx]
            else:
                target = OBJECT_GOALS[step["object"]]
            complete = np.linalg.norm(obj_qp[..., idx - 9] - target) < BONUS_THRESH
            if complete and prefix_complete:
                completions.append(step)
            prefix_complete = prefix_complete and complete
        for step in completions:
            self.tasks_to_complete.remove(step)
        return float(len(completions))

    def _achieved(self) -> dict[str, bool]:
        """Per object: noisy slice within threshold of its forward goal."""
        obj_qp = self.scene.obs_dict["obj_qp"]
        return {
            obj: bool(np.linalg.norm(obj_qp[..., idx - 9] - OBJECT_GOALS[obj])
                      < BONUS_THRESH)
            for obj, idx in OBJECT_QPOS.items()
        }

    def _build_info(self, spec: SkillSpec, result) -> dict:
        achieved = self._achieved()
        reward_dropped = (
            result.success
            and spec.kind == "interact"
            and spec.direction == "forward"
            and not achieved.get(spec.object, True)
        )
        return {
            "skill_id": spec.id,
            "skill_success": result.success,
            "reward_dropped_by_noise": reward_dropped,
            "achieved_goal": achieved,
            "skill_history": list(self.skill_history),
            "tasks_remaining": _remaining_view(self.tasks_to_complete),
            "trajectory_len": 1,
            "pool_sample": {
                "label": result.diagnostics.get("pool_label"),
                "idx": result.diagnostics.get("pool_idx"),
            },
            "obj_noise": result.diagnostics.get("obj_noise"),
            "step_count": self._step_count,
            "error": None,
        }

    def _error_return(self, exc: OntologyError):
        obs = self.scene.get_obs()
        info = {
            "skill_id": None,
            "skill_success": False,
            "reward_dropped_by_noise": False,
            "achieved_goal": {},
            "skill_history": list(self.skill_history),
            "tasks_remaining": list(self.tasks_to_complete),
            "trajectory_len": 0,
            "pool_sample": {"label": None, "idx": None},
            "obj_noise": None,
            "step_count": self._step_count,
            "error": {"type": type(exc).__name__, "msg": str(exc)},
        }
        return obs, 0.0, bool(not self.tasks_to_complete), info


class MultiSkillEnv:
    """``len(tasks)`` skill environments stepped in lockstep.

    A finished environment is skipped: it returns a zero observation and
    ``{"skipped": True}`` until the next reset.
    """

    def __init__(self, skills_yaml: str | Path, robot_pool_dir: str | Path,
                 tasks: list[dict] | None, noise_scale: float | None = None,
                 seed: int = 0, deterministic: bool = False, noise_mode: str = "standard"):
        self.skills_yaml = Path(skills_yaml)
        self.robot_pool_dir = Path(robot_pool_dir)
        self.registry = load_registry(self.skills_yaml)
        self.pool = RobotQposPool(self.robot_pool_dir)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        if noise_mode not in ("standard", "bounded"):
            raise ValueError(f"unknown Kitchen noise_mode {noise_mode!r}")
        self.noise_mode = noise_mode
        self.noise_scale = (
            0.0 if deterministic or noise_mode == "bounded"
            else (noise_scale if noise_scale is not None else 0.3))
        if not tasks:
            raise ValueError("configure requires a non-empty 'tasks' list")
        self.task_list: list[KitchenXLTask] = []
        self.env_list: list[SkillEnv] = []
        for i, entry in enumerate(tasks):
            task = self._resolve_task(entry)
            noise = (BoundedObjectNoise() if noise_mode == "bounded" and not deterministic
                     else make_noise(self.noise_scale, self.pool.endpoint_std))
            self.env_list.append(SkillEnv(
                task, self.registry, TeleportTransition(self.pool, noise),
                seed=self.seed + i))
            self.task_list.append(task)
        self.reset_model()

    @staticmethod
    def _resolve_task(entry: dict) -> KitchenXLTask:
        if "task" not in entry:
            raise ValueError(f"tasks entry needs 'task': {entry}")
        return KitchenXLTask.from_dict(entry["task"])

    def reset_model(self) -> list[np.ndarray]:
        self.obs_list = [e.reset_model() for e in self.env_list]
        self.done_list = [False] * len(self.env_list)
        self._dummy_obs = np.zeros_like(self.obs_list[0])
        return self.obs_list

    def render_studio(self, width: int = 224, height: int = 224) -> list[dict]:
        """Studio-camera RGB frames of every environment, keyed by camera name."""
        return [e.scene.render_studio(width, height) for e in self.env_list]

    def reseed(self, seed: int) -> list[np.ndarray]:
        """Replace each skill generator with ``default_rng(seed + i)`` and reset."""
        self.seed = int(seed)
        for i, env in enumerate(self.env_list):
            env.rng = np.random.default_rng(self.seed + i)
        return self.reset_model()

    def step(self, skills):
        if len(skills) != len(self.env_list):
            raise ValueError(
                f"skills count ({len(skills)}) != envs ({len(self.env_list)})")
        new_obs, infos = [], []
        rewards = np.zeros(len(self.env_list))
        for i, (env, sid) in enumerate(zip(self.env_list, skills)):
            if self.done_list[i]:
                new_obs.append(self._dummy_obs)
                infos.append({"skipped": True})
                continue
            obs, r, done, info = env.step_skill(str(sid))
            rewards[i] = r
            if done:
                self.done_list[i] = True
            new_obs.append(obs)
            infos.append(info)
        self.obs_list = new_obs
        return new_obs, rewards, list(self.done_list), infos

    def set_state(self, states) -> list[np.ndarray]:
        """Write one state per environment, or broadcast a non-list state."""
        if not isinstance(states, (list, tuple)):
            states = [states] * len(self.env_list)
        self.obs_list = [e.set_state(s) for e, s in zip(self.env_list, states)]
        self.done_list = [False] * len(self.env_list)
        return self.obs_list

    @property
    def config(self) -> dict:
        return {
            "skills_yaml": str(self.skills_yaml),
            "robot_pool_dir": str(self.robot_pool_dir),
            # No fallback pose sources exist; kept for reply compatibility.
            "forge_dir": None,
            "keypoints_path": None,
            "skills": list(self.registry.keys()),
            "pool": self.pool.describe(),
            "pool_sources": {k: "augmented" for k in self.pool.describe()},
            "noise_mode": self.noise_mode,
            "noise_scale": self.noise_scale,
            "deterministic": self.deterministic,
            "seed": self.seed,
            "envs": [
                {"task": str(t), "subtasks": list(t.subtasks)}
                for t in self.task_list
            ],
        }
