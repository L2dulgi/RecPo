"""Franka Kitchen scene: MuJoCo model, reset state, sensor noise, cameras.

This is the part of D4RL's Kitchen environment (``d4rl.kitchen``, built on
``adept_envs``) that the skill-level environment uses. The skill interface
never integrates physics. It writes joint configurations, runs MuJoCo's
forward kinematics, and reads observations. The model, initial configuration,
reset sequence and observation noise reproduce D4RL's, including the order of
random draws. See ``NOTICE`` for provenance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from dm_control import mujoco
from dm_control.mujoco import engine

from kitchen.tasks import goal_vector

MODEL_XML = Path(__file__).resolve().parent / "assets" / "kitchen.xml"
N_ROBOT = 9       # 7 arm joints and 2 gripper fingers
N_OBJECT = 21     # object joints, the trailing qpos entries

# Initial configuration (adept_envs KitchenV0.init_qpos).
INIT_QPOS = np.array([
    1.48388023e-01, -1.76848573e+00, 1.84390296e+00, -2.47685760e+00,
    2.60252026e-01, 7.12533105e-01, 1.59515394e+00, 4.79267505e-02,
    3.71350919e-02, -2.66279850e-04, -5.18043486e-05, 3.12877220e-05,
    -4.51199853e-05, -3.90842156e-06, -4.22629655e-05, 6.28065475e-05,
    4.04984708e-05, 4.62730939e-04, -2.26906415e-04, -4.65501369e-04,
    -6.44129196e-03, -1.77048263e-03, 1.08009684e-03, -2.69397440e-01,
    3.50383255e-01, 1.61944683e+00, 1.00618764e+00, 4.06395120e-03,
    -6.62095997e-03, -2.68278933e-04])

# Sensor noise: observed qpos = qpos + NOISE_RATIO * amp * U(-1, 1), per DOF.
# Amplitudes are ``pos_noise_amp`` of adept_envs' franka_config.xml; the
# ratio is KitchenV0.robot_noise_ratio.
NOISE_RATIO = 0.1
POS_NOISE_AMP = np.array(
    [0.1] * 9 + [0.005] * 2 + [0.0005] * 6 + [0.005] * 3 + [0.1] * 3
    + [0.005] * 3 + [0.1] * 3 + [0.005])
# adept_envs refreshes a 5-entry observation cache on every reset.
_RESET_OBSERVATIONS = 5

STUDIO_CAMERAS = ("overview", "ovens", "pannels", "cabinets", "wrist")
_STUDIO_POSES = {
    "overview": dict(distance=2.2, lookat=[-0.2, 0.5, 2.0], azimuth=70, elevation=-35),
    "ovens": dict(distance=1.2, lookat=[-0.6, 0.3, 2.0], azimuth=50, elevation=-35),
    "pannels": dict(distance=1.2, lookat=[0.0, 1.3, 2.3], azimuth=65, elevation=0),
    "cabinets": dict(distance=1.3, lookat=[0.0, 0.9, 2.7], azimuth=40, elevation=0),
}


def unseeded_generator() -> np.random.Generator:
    """Equivalent of gym 0.24 ``seeding.np_random(None)``.

    A PCG64 generator over fresh operating-system entropy. The sensor-noise
    stream is therefore not controlled by the episode seed.
    """
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(None)))


class KitchenScene:
    """One MuJoCo Kitchen instance with D4RL's noisy observation."""

    def __init__(self):
        self.np_random = unseeded_generator()
        self.physics = mujoco.Physics.from_xml_path(str(MODEL_XML))
        self.init_qpos = INIT_QPOS.copy()
        self.goal = goal_vector()
        self.obs_dict: dict[str, np.ndarray] = {}
        self._cameras = None
        self._cameras_size = None

    @property
    def qpos(self) -> np.ndarray:
        return self.physics.data.qpos

    def reset(self, qpos: np.ndarray | None = None) -> np.ndarray:
        """Reset to the initial configuration and return an observation."""
        self.physics.reset()
        self.physics.data.qpos[:] = self.init_qpos if qpos is None else qpos
        self.physics.data.qvel[:] = 0.0
        self.physics.forward()
        for _ in range(_RESET_OBSERVATIONS):
            self._observe()
        self.physics.forward()
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        """60-dimensional observation: noisy qpos (30) and the goal vector (30)."""
        qp, obj_qp = self._observe()
        self.obs_dict = {"qp": qp, "obj_qp": obj_qp}
        return np.concatenate([qp, obj_qp, self.goal])

    def set_state(self, state_vector) -> np.ndarray:
        """Write qpos (and optionally qvel) and return an observation."""
        nq, nv = self.physics.model.nq, self.physics.model.nv
        n = len(state_vector)
        if n == nq + nv:
            qpos, qvel = state_vector[:nq], state_vector[nq:]
        elif n == 2 * nq:
            qpos, qvel = state_vector[:nq], np.zeros(nv)
        elif n == nq:
            qpos, qvel = state_vector, np.zeros(nv)
        else:
            raise ValueError(
                f"state vector length {n} not in "
                f"{{nq={nq}, nq+nv={nq+nv}, 2*nq={2*nq}}}")
        self.physics.data.qpos[:] = qpos
        self.physics.data.qvel[:] = qvel
        self.physics.forward()
        return self.get_obs()

    def _observe(self):
        """Noisy (robot qpos, object qpos), drawing noise in adept_envs order.

        adept_envs also perturbs velocities. Those draws are kept so the noise
        stream matches, although velocities are not observed.
        """
        data, rng = self.physics.data, self.np_random
        qp = data.qpos[:N_ROBOT].copy()
        obj_qp = data.qpos[-N_OBJECT:].copy()
        qp += NOISE_RATIO * POS_NOISE_AMP[:N_ROBOT] * rng.uniform(
            low=-1., high=1., size=N_ROBOT)
        rng.uniform(low=-1., high=1., size=N_ROBOT)
        obj_qp += NOISE_RATIO * POS_NOISE_AMP[-N_OBJECT:] * rng.uniform(
            low=-1., high=1., size=N_OBJECT)
        rng.uniform(low=-1., high=1., size=N_OBJECT)
        return qp, obj_qp

    def render_studio(self, width: int = 224, height: int = 224) -> dict:
        """RGB frames from the five studio cameras, keyed by camera name."""
        if self._cameras is None or self._cameras_size != (height, width):
            cams = {}
            for name in STUDIO_CAMERAS[:-1]:
                cams[name] = engine.MovableCamera(self.physics, height, width)
                cams[name].set_pose(**_STUDIO_POSES[name])
            wrist = self.physics.model.name2id("eye_in_hand", "camera")
            cams["wrist"] = engine.Camera(
                self.physics, height, width, camera_id=wrist)
            self._cameras, self._cameras_size = cams, (height, width)
        return {name: cam.render() for name, cam in self._cameras.items()}
