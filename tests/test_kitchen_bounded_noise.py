"""Bounded physical states must satisfy Kitchen rewards even with sensor error."""
import numpy as np
import pytest

pytest.importorskip("dm_control")
from kitchen.env import MultiSkillEnv
from kitchen.server import DEFAULT_SKILLS_YAML
from kitchen.skills import load_registry
from kitchen.sim import INIT_QPOS, NOISE_RATIO, POS_NOISE_AMP
from kitchen.tasks import BONUS_THRESH, OBJECT_GOALS, OBJECT_QPOS


def test_bounded_reset_and_ordered_rewards(tmp_path):
    skills = {}
    for skill in load_registry(DEFAULT_SKILLS_YAML).values():
        if skill.kind == "interact":
            skills[skill.object, skill.direction] = skill.id

    # A short contact trajectory for each label supplies both pose-pool phases.
    steps = []
    for i, (obj, idx) in enumerate(OBJECT_QPOS.items()):
        trajectory = np.tile(INIT_QPOS, (32, 1))
        trajectory[18:, idx[0]] += 0.4
        np.savez(tmp_path / f"{i}.npz", observations=trajectory,
                 skills=np.repeat(obj, 32), skill_done=np.arange(32) == 31)
        steps.extend([{"object": obj, "direction": d} for d in ("forward", "reverse")])

    env = MultiSkillEnv(DEFAULT_SKILLS_YAML, tmp_path, [{"task": {"sequence": steps}}],
                        noise_mode="bounded")
    scene = env.env_list[0].scene
    starts = []
    ends = []
    for seed in (1, 2, 1):
        env.reseed(seed)
        starts.append(scene.qpos.copy())
        np.testing.assert_array_equal(scene.qpos[:9], INIT_QPOS[:9])
        for obj, idx in OBJECT_QPOS.items():
            assert np.linalg.norm(scene.qpos[idx] - INIT_QPOS[idx]) < 0.02
            assert np.linalg.norm(scene.qpos[idx] - OBJECT_GOALS[obj]) > (
                BONUS_THRESH + np.linalg.norm(NOISE_RATIO * POS_NOISE_AMP[idx]))
        endpoints = []
        for i, step in enumerate(steps):
            obj, direction = step["object"], step["direction"]
            idx = OBJECT_QPOS[obj]
            before = scene.qpos.copy()
            _, reward, done, _ = env.step([skills[obj, direction]])
            assert reward[0] == 1
            assert done[0] == (i == len(steps) - 1)
            other = np.setdiff1d(np.arange(9, 30), idx)
            np.testing.assert_array_equal(scene.qpos[other], before[other])
            goal = OBJECT_GOALS[obj] if direction == "forward" else INIT_QPOS[idx]
            error = np.linalg.norm(scene.qpos[idx] - goal)
            endpoints.extend(scene.qpos[idx])
            assert error < 0.02
            assert error + np.linalg.norm(NOISE_RATIO * POS_NOISE_AMP[idx]) < BONUS_THRESH
        ends.append(endpoints)
    assert not np.array_equal(ends[0], ends[1])
    np.testing.assert_array_equal(ends[0], ends[2])
    assert not np.array_equal(starts[0], starts[1])
    np.testing.assert_array_equal(starts[0], starts[2])
