"""Skill registry and the teleport transition that executes a skill.

``configs/skills.yaml`` declares three kinds of skill:

* ``interact``: move one object forward (to its goal) or in reverse (to its
  initial value). ``robot_pool_keys`` names the pose-pool labels the robot's
  end pose is drawn from.
* ``meta``: ``noop`` keeps the state; ``go_home`` returns the robot joints
  to the initial configuration.
* ``composite`` (``macros``): two or more non-composite skills run in order.

An interact skill is executed in one step, without physics:

1. With probability ``1 - success_prob`` it fails and the state is unchanged.
2. The object's joints are set to the forward goal or reverse initial value,
   plus object endpoint noise (:mod:`kitchen.noise`).
3. The robot's 9 joints are set to a pose drawn from the pool: a ``post``
   pose for forward skills, a ``pre`` pose for reverse skills.
4. The object's limited joints are clamped to the model's joint range.

All other joints keep their values. No precondition on the current state is
checked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import yaml

from kitchen.errors import SkillsConfigError
from kitchen.tasks import DIRECTIONS, OBJECT_GOALS, OBJECT_QPOS

_SKILL_KINDS = ("interact", "meta")


@dataclass(frozen=True)
class SkillSpec:
    id: str
    kind: str
    object: str | None = None
    direction: str | None = None
    success_prob: float = 1.0
    robot_pool_keys: tuple[str, ...] = ()
    composes: tuple[str, ...] = ()


def load_registry(path: str | Path) -> Mapping[str, SkillSpec]:
    """Parse and validate a skills YAML file into ``{skill id: SkillSpec}``."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "skills" not in raw:
        raise SkillsConfigError(f"{path}: missing top-level 'skills' list")
    default_success = float((raw.get("defaults") or {}).get("success_prob", 1.0))

    specs: dict[str, SkillSpec] = {}
    for entry in raw["skills"]:
        _add(specs, _build_skill(entry, default_success, path), path)
    for entry in raw.get("macros") or []:
        _add(specs, _build_composite(entry, path), path)

    for spec in specs.values():
        if spec.kind != "composite":
            continue
        if len(spec.composes) < 2:
            raise SkillsConfigError(
                f"{path}: {spec.id!r}: composes must be a list of length >=2")
        for child in spec.composes:
            if child not in specs:
                raise SkillsConfigError(
                    f"{path}: {spec.id!r}: unknown child {child!r}")
            if specs[child].kind == "composite":
                raise SkillsConfigError(
                    f"{path}: {spec.id!r}: nested composite "
                    f"({child!r}) not allowed")
    return MappingProxyType(specs)


def _add(specs: dict, spec: SkillSpec, source) -> None:
    if spec.id in specs:
        raise SkillsConfigError(f"{source}: duplicate skill id {spec.id!r}")
    specs[spec.id] = spec


def _entry_id_kind(entry, source, what: str) -> tuple[str, str]:
    if not isinstance(entry, dict):
        raise SkillsConfigError(
            f"{source}: {what} entry must be mapping, got {entry!r}")
    try:
        return str(entry["id"]), str(entry["kind"])
    except KeyError as e:
        raise SkillsConfigError(
            f"{source}: {what} entry missing {e.args[0]!r}") from None


def _build_composite(entry, source) -> SkillSpec:
    sid, kind = _entry_id_kind(entry, source, "macro")
    if kind != "composite":
        raise SkillsConfigError(
            f"{source}: {sid}: macro kind must be 'composite', got {kind!r}")
    composes = tuple(str(c) for c in (entry.get("composes") or []))
    return SkillSpec(id=sid, kind="composite", composes=composes)


def _build_skill(entry, default_success: float, source) -> SkillSpec:
    sid, kind = _entry_id_kind(entry, source, "skill")
    if kind not in _SKILL_KINDS:
        raise SkillsConfigError(
            f"{source}: {sid}: kind must be in {_SKILL_KINDS}, got {kind!r}")
    success_prob = float(entry.get("success_prob", default_success))
    if not 0.0 <= success_prob <= 1.0:
        raise SkillsConfigError(
            f"{source}: {sid}: success_prob {success_prob} not in [0,1]")
    pool_keys = tuple(entry.get("robot_pool_keys") or ())
    obj = direction = None
    if kind == "interact":
        obj, direction = entry.get("object"), entry.get("direction")
        if obj not in OBJECT_QPOS:
            raise SkillsConfigError(f"{source}: {sid}: unknown object {obj!r}")
        if direction not in DIRECTIONS:
            raise SkillsConfigError(
                f"{source}: {sid}: direction must be in {DIRECTIONS},"
                f" got {direction!r}")
        if not pool_keys:
            raise SkillsConfigError(
                f"{source}: {sid}: interact skills need robot_pool_keys")
    elif sid not in _META_HANDLERS:
        raise SkillsConfigError(f"no meta handler for {sid!r}")
    return SkillSpec(id=sid, kind=kind, object=obj, direction=direction,
                     success_prob=success_prob, robot_pool_keys=pool_keys)


# -- transition -----------------------------------------------------------
@dataclass
class TransitionResult:
    new_qpos: np.ndarray
    success: bool
    diagnostics: dict = field(default_factory=dict)


def _meta_noop(scene, qpos):
    return qpos


def _meta_go_home(scene, qpos):
    qpos = qpos.copy()
    qpos[:9] = scene.init_qpos[:9]
    return qpos


_META_HANDLERS = {"noop": _meta_noop, "go_home": _meta_go_home}


def _clamp_to_joint_range(qpos: np.ndarray, idx, model) -> None:
    """Clamp limited joints in ``idx`` to their range, in place.

    ``idx`` holds qpos indices. They equal joint indices for every limited
    joint of this model (qpos 0-22 are one-dimensional joints; the kettle's
    free joint is unlimited).
    """
    for qi in np.atleast_1d(idx).tolist():
        if qi >= model.njnt or not bool(model.jnt_limited[qi]):
            continue
        lo, hi = model.jnt_range[qi]
        if qpos[qi] < lo:
            qpos[qi] = lo
        elif qpos[qi] > hi:
            qpos[qi] = hi


class TeleportTransition:
    """Executes one non-composite skill by writing its end configuration."""

    def __init__(self, pool, noise):
        self.pool = pool
        self.noise = noise

    def apply(self, scene, spec: SkillSpec, rng) -> TransitionResult:
        current = scene.qpos[:30].copy()
        diag: dict = {}

        if spec.kind == "meta":
            return TransitionResult(
                _META_HANDLERS[spec.id](scene, current), True, diag)

        if rng.random() > spec.success_prob:
            return TransitionResult(current, False, diag)

        idx = OBJECT_QPOS[spec.object]
        if spec.direction == "forward":
            end_mean = np.asarray(OBJECT_GOALS[spec.object], dtype=np.float64)
        else:
            end_mean = np.asarray(scene.init_qpos[idx], dtype=np.float64)

        obj_end = self.noise.sample(spec.object, end_mean, rng, model=scene.physics.model)
        phase = "pre" if spec.direction == "reverse" else "post"
        robot_end, (pool_label, pool_idx) = self.pool.sample(
            spec.robot_pool_keys, rng, phase=phase)

        new_qpos = current.copy()
        new_qpos[idx] = obj_end
        new_qpos[:9] = robot_end
        _clamp_to_joint_range(new_qpos, idx, scene.physics.model)
        diag.update(pool_label=pool_label, pool_idx=pool_idx,
                    obj_noise=(obj_end - end_mean).tolist())
        return TransitionResult(new_qpos, True, diag)
